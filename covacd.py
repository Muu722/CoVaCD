"""Core CoVaCD decoding module."""

from __future__ import annotations

import inspect
import math
import warnings
from typing import Iterable

import torch
import torch.nn.functional as F

DEFAULT_EPS = 1e-8
PROB_FLOOR = 1e-9
FILTER_VALUE = -1e9

QUERY_PROMPT = (
    "Answer the question based on your internal knowledge **with one or few words**.\n\n"
    "Question: {query} \n\nThe answer is "
)

CONTEXT_PROMPT = (
    "Given the following information:\n{context}\n\n"
    "Answer the question based on the given information **with one or few words**.\n\n"
    "Question: {query} \n\nThe answer is "
)


def format_passage(doc: str | dict) -> str:
    """Format a passage object or raw string into the prompt passage representation."""
    if isinstance(doc, str):
        return doc
    title = str(doc.get("title", "")).strip()
    text = str(doc.get("text", "")).strip()
    return f"[Title: {title}] {text}" if title else text


def build_prompts(question: str, passages: list[str | dict]) -> tuple[str, list[str]]:
    """Build the full-context prompt and the K+1 predictive subview prompts (query-only + K docs)."""
    docs = [format_passage(d) for d in passages]
    full_prompt = CONTEXT_PROMPT.format(context="\n".join(docs), query=question)
    query_prompt = QUERY_PROMPT.format(query=question)
    doc_prompts = [CONTEXT_PROMPT.format(context=d, query=question) for d in docs]
    return full_prompt, [query_prompt] + doc_prompts


def relative_top_mask(
    z_c: torch.Tensor,
    relative_top: float,
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """Return boolean mask (True = filtered out) matching adaptive relative-top truncation."""
    if not 0.0 <= relative_top <= 1.0:
        raise ValueError(f"relative_top must be in [0.0, 1.0], got {relative_top}")
    if relative_top == 0.0:
        return torch.zeros_like(z_c, dtype=torch.bool)
    keep = max(1, min(int(min_tokens_to_keep), z_c.shape[-1]))
    scores_norm = F.log_softmax(z_c.float(), dim=-1)
    sorted_logits, _ = torch.sort(scores_norm, descending=True)
    min_thresh = sorted_logits[..., keep - 1]
    probs_max = scores_norm.max(dim=-1).values
    probs_thresh = torch.minimum(min_thresh, probs_max + math.log(relative_top)).unsqueeze(-1)
    return scores_norm < probs_thresh


def compute_subview_descriptors(
    z_c_f: torch.Tensor,
    z_sub_f: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-subview Shannon entropy and normalized JSD against the full-context reference."""
    p_c = z_c_f.exp()
    p_sub = z_sub_f.exp()
    h = -(p_sub * (p_sub + PROB_FLOOR).log()).sum(dim=-1)
    p = p_sub.clamp_min(PROB_FLOOR)
    q = p_c.unsqueeze(0).clamp_min(PROB_FLOOR)
    m = (0.5 * (p + q)).clamp_min(PROB_FLOOR)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    j = 0.5 * (kl_pm + kl_qm) / math.log(2.0)
    return h, j


def covacd_step(
    z_c: torch.Tensor,
    z_sub: torch.Tensor,
    alpha: float,
    tau: float,
    gamma: float,
    temp: float = 1.0,
    eps: float = DEFAULT_EPS,
    relative_top: float = 0.1,
    min_tokens_to_keep: int = 1,
    return_routing: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute one CoVaCD decision-level fusion decoding step.

    Args:
        z_c: Full-context next-token logits or log-probabilities, shape ``[V]``.
        z_sub: Predictive subview next-token logits or log-probabilities, shape ``[K+1, V]``.
        alpha: Weighting coefficient balancing normalized entropy and JSD.
        tau: Partition threshold separating reinforcement (``s < tau``) and correction (``s >= tau``).
        gamma: Contrastive-correction mixing weight in ``[0, 1]``.
        temp: Group-wise softmax temperature ``T_r``.
        eps: Numerical stability constant in min-max normalization.
        relative_top: Adaptive plausibility threshold ``rho`` in ``[0, 1]`` (``0`` disables filtering).
        min_tokens_to_keep: Minimum candidate tokens retained by relative-top filtering.
        return_routing: If ``True``, return ``(fused, routing_info)`` with ``scores`` and masks.

    Returns:
        Fused next-token score tensor of shape ``[V]`` (or ``(fused, routing_info)``).
    """
    if not 0.0 <= relative_top <= 1.0:
        raise ValueError(f"relative_top must be in [0.0, 1.0], got {relative_top}")
    if z_sub.ndim != 2 or z_sub.shape[0] == 0:
        raise ValueError(f"z_sub must have shape [N, V] with N >= 1, got {tuple(z_sub.shape)}")

    z_c_f = F.log_softmax(z_c.float(), dim=-1)
    z_sub_f = F.log_softmax(z_sub.float(), dim=-1)

    h, j = compute_subview_descriptors(z_c_f, z_sub_f)

    h_hat = (h - h.min()) / (h.max() - h.min() + eps)
    j_hat = (j - j.min()) / (j.max() - j.min() + eps)
    scores = (1.0 - alpha) * h_hat + alpha * j_hat

    rein_mask = scores < tau
    corr_mask = ~rein_mask

    delta_plus = torch.zeros_like(z_c_f)
    delta_minus = torch.zeros_like(z_c_f)

    if rein_mask.any():
        w_plus = F.softmax((1.0 - scores[rein_mask]) / temp, dim=0)
        delta_plus = (w_plus.unsqueeze(-1) * z_sub_f[rein_mask]).sum(dim=0)

    if corr_mask.any():
        w_minus = F.softmax(scores[corr_mask] / temp, dim=0)
        delta_minus = (w_minus.unsqueeze(-1) * (z_c_f.unsqueeze(0) - z_sub_f[corr_mask])).sum(dim=0)

    fused = z_c_f + (1.0 - gamma) * delta_plus + gamma * delta_minus
    if relative_top > 0.0:
        mask = relative_top_mask(z_c_f, relative_top, min_tokens_to_keep=min_tokens_to_keep)
        fused = fused.masked_fill(mask, FILTER_VALUE)

    if return_routing:
        return fused, {"scores": scores, "rein_mask": rein_mask, "corr_mask": corr_mask}
    return fused


def _input_device(model) -> torch.device:
    """Determine target device for tokenized inputs (handles multi-GPU device_map='auto')."""
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None and hasattr(emb, "weight"):
        return emb.weight.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(getattr(model, "device", "cpu"))


def _eos_token_ids(tokenizer) -> set[int]:
    """Normalize single or multi-value tokenizer EOS token IDs into a set of ints."""
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return set()
    if isinstance(eos, Iterable) and not isinstance(eos, (str, bytes)):
        return {int(x) for x in eos if x is not None}
    return {int(eos)}


def _last_logit_kwargs(model) -> dict[str, int]:
    """Return forward kwargs that request only the last position logits when supported."""
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return {}
    if "logits_to_keep" in params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": 1}
    return {}


def _warn_if_truncated(attention_mask: torch.Tensor, max_length: int) -> None:
    """Warn if any prompt reached max_length and may have been left-truncated."""
    if attention_mask.shape[-1] >= max_length and bool((attention_mask.sum(dim=-1) >= max_length).any().item()):
        warnings.warn(
            f"One or more prompts reached max_length={max_length} and may have been truncated from the left.",
            RuntimeWarning,
            stacklevel=3,
        )


@torch.no_grad()
def generate_covacd(
    model,
    tokenizer,
    question: str,
    passages: list[str | dict],
    alpha: float,
    tau: float,
    gamma: float,
    temp: float = 1.0,
    eps: float = DEFAULT_EPS,
    relative_top: float = 0.1,
    max_new_tokens: int = 20,
    max_length: int = 4096,
    exclude_step0_eos: bool = False,
) -> str:
    """Autoregressively decode an answer with CoVaCD across the shared KV-cached branches."""
    full_prompt, view_prompts = build_prompts(question, passages)
    all_prompts = [full_prompt] + view_prompts
    n_branches = len(all_prompts)
    dev = _input_device(model)
    eos_ids = _eos_token_ids(tokenizer)
    fwd_kwargs = _last_logit_kwargs(model)

    inputs = tokenizer(
        all_prompts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(dev)
    _warn_if_truncated(inputs.attention_mask, max_length)

    input_ids = inputs.input_ids
    attention_mask = inputs.attention_mask
    past_key_values = None
    generated: list[int] = []

    for step_idx in range(max_new_tokens):
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
            **fwd_kwargs,
        )
        past_key_values = out.past_key_values
        log_probs = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)

        fused = covacd_step(
            z_c=log_probs[0],
            z_sub=log_probs[1:],
            alpha=alpha,
            tau=tau,
            gamma=gamma,
            temp=temp,
            eps=eps,
            relative_top=relative_top,
        )
        if exclude_step0_eos and step_idx == 0 and eos_ids:
            fused = fused.clone()
            for eid in eos_ids:
                if 0 <= eid < fused.shape[-1]:
                    fused[eid] = FILTER_VALUE
        next_tok = int(fused.argmax(dim=-1).item())
        generated.append(next_tok)
        if next_tok in eos_ids:
            break

        input_ids = torch.full((n_branches, 1), next_tok, dtype=torch.long, device=dev)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((n_branches, 1), dtype=torch.long, device=dev)],
            dim=-1,
        )

    return tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)


@torch.no_grad()
def generate_greedy(
    model,
    tokenizer,
    question: str,
    passages: list[str | dict],
    max_new_tokens: int = 20,
    max_length: int = 4096,
    exclude_step0_eos: bool = False,
) -> str:
    """Autoregressively decode full-context greedy output with matching prompt and KV loop."""
    full_prompt, _ = build_prompts(question, passages)
    dev = _input_device(model)
    eos_ids = _eos_token_ids(tokenizer)
    fwd_kwargs = _last_logit_kwargs(model)

    inputs = tokenizer(
        [full_prompt],
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(dev)
    _warn_if_truncated(inputs.attention_mask, max_length)

    input_ids = inputs.input_ids
    attention_mask = inputs.attention_mask
    past_key_values = None
    generated: list[int] = []

    for step_idx in range(max_new_tokens):
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
            **fwd_kwargs,
        )
        past_key_values = out.past_key_values
        step_logits = out.logits[0, -1, :].float()
        if exclude_step0_eos and step_idx == 0 and eos_ids:
            step_logits = step_logits.clone()
            for eid in eos_ids:
                if 0 <= eid < step_logits.shape[-1]:
                    step_logits[eid] = FILTER_VALUE
        next_tok = int(step_logits.argmax(dim=-1).item())
        generated.append(next_tok)
        if next_tok in eos_ids:
            break

        input_ids = torch.full((1, 1), next_tok, dtype=torch.long, device=dev)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((1, 1), dtype=torch.long, device=dev)],
            dim=-1,
        )

    return tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
