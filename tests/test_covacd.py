"""Offline CPU unit, golden-fixture parity, KV-cache equivalence, and CLI tests for CoVaCD."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

RELEASE_DIR = Path(__file__).resolve().parents[1]
if str(RELEASE_DIR) not in sys.path:
    sys.path.insert(0, str(RELEASE_DIR))

import covacd  # noqa: E402
import evaluate  # noqa: E402
import run as covacd_run  # noqa: E402

GOLDEN_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_step_fixture.json"


class _CharMockTokenizer:
    """Minimal deterministic left-padding byte-level tokenizer for CPU tests."""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_size: int = 256) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "</s>"
        self.vocab_size = vocab_size
        self.name_or_path = "mock-llama"

    def _encode_one(self, text: str, max_length: int) -> list[int]:
        ids = [self.bos_token_id] + [32 + (b % (self.vocab_size - 32)) for b in text.encode("utf-8")]
        if len(ids) > max_length:
            ids = ids[-max_length:]
        return ids

    def __call__(
        self,
        texts: list[str] | str,
        padding: bool = False,
        truncation: bool = False,
        max_length: int = 512,
        return_tensors: str | None = None,
    ):
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self._encode_one(t, max_length if truncation else 10**9) for t in texts]
        width = max(len(x) for x in encoded) if padding else len(encoded[0])
        input_ids = []
        attention_mask = []
        for ids in encoded:
            pad_len = width - len(ids)
            input_ids.append([self.pad_token_id] * pad_len + ids)
            attention_mask.append([0] * pad_len + [1] * len(ids))

        class _Batch(dict):
            def __getattr__(self, name):
                return self[name]

            def to(self, device):
                return _Batch({k: v.to(device) for k, v in self.items()})

        return _Batch(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        )

    def decode(
        self,
        token_ids,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        chars = []
        for idx in ids:
            if skip_special_tokens and idx in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
                continue
            chars.append(chr(32 + ((idx - 32) % 95)))
        return "".join(chars)


def _reference_covacd_step(
    z_c: torch.Tensor,
    z_sub: torch.Tensor,
    alpha: float,
    tau: float,
    gamma: float,
    temp: float,
    eps: float = 1e-8,
    relative_top: float = 0.1,
) -> torch.Tensor:
    """Independent scalar-loop verification of CoVaCD fusion step."""
    p_c = z_c.exp()
    p_sub = z_sub.exp()
    hs = []
    js = []
    for i in range(p_sub.shape[0]):
        p_i = p_sub[i]
        h_i = -(p_i * torch.log(p_i + 1e-9)).sum()
        p_c_s = p_c.clamp_min(1e-9)
        p_i_s = p_i.clamp_min(1e-9)
        m_i = (0.5 * (p_i_s + p_c_s)).clamp_min(1e-9)
        jsd_i = 0.5 * (
            (p_i_s * (p_i_s.log() - m_i.log())).sum() + (p_c_s * (p_c_s.log() - m_i.log())).sum()
        ) / math.log(2.0)
        hs.append(h_i)
        js.append(jsd_i)
    h_t = torch.stack(hs)
    j_t = torch.stack(js)
    h_hat = (h_t - h_t.min()) / (h_t.max() - h_t.min() + eps)
    j_hat = (j_t - j_t.min()) / (j_t.max() - j_t.min() + eps)
    s_t = (1.0 - alpha) * h_hat + alpha * j_hat

    rein_idx = [i for i in range(len(s_t)) if s_t[i].item() < tau]
    corr_idx = [i for i in range(len(s_t)) if s_t[i].item() >= tau]

    delta_plus = torch.zeros_like(z_c)
    delta_minus = torch.zeros_like(z_c)
    if rein_idx:
        w_p = F.softmax((1.0 - s_t[rein_idx]) / temp, dim=0)
        for wi, idx in zip(w_p, rein_idx):
            delta_plus = delta_plus + wi * z_sub[idx]
    if corr_idx:
        w_m = F.softmax(s_t[corr_idx] / temp, dim=0)
        for wi, idx in zip(w_m, corr_idx):
            delta_minus = delta_minus + wi * (z_c - z_sub[idx])

    fused = z_c + (1.0 - gamma) * delta_plus + gamma * delta_minus
    if relative_top > 0.0:
        thresh = z_c.max() + math.log(relative_top)
        fused = fused.masked_fill(z_c < thresh, covacd.FILTER_VALUE)
    return fused


def test_prompts_match_canonical_format():
    full_prompt, view_prompts = covacd.build_prompts(
        "Where is Paris?",
        [{"title": "France", "text": "Paris is the capital of France."}, "Plain text doc."],
    )
    assert len(view_prompts) == 3
    assert view_prompts[0].startswith("Answer the question based on your internal knowledge **with one or few words**.")
    assert "[Title: France] Paris is the capital of France.\nPlain text doc." in full_prompt
    assert "[Title: France] Paris is the capital of France." in view_prompts[1]
    assert "Plain text doc." in view_prompts[2]


def test_frozen_yaml_presets():
    cfg_path = RELEASE_DIR / "configs" / "covacd.yaml"
    l2 = covacd_run.load_config(cfg_path, "llama2")
    l3 = covacd_run.load_config(cfg_path, "llama3")
    q25 = covacd_run.load_config(cfg_path, "qwen2.5")
    assert l2["alpha"] == pytest.approx(1.0 / 3.0) and (l2["tau"], l2["gamma"], l2["temp"]) == (0.3, 0.10, 0.10)
    assert l3["alpha"] == pytest.approx(1.0 / 3.0) and (l3["tau"], l3["gamma"], l3["temp"]) == (0.2, 0.90, 1.00)
    assert q25["alpha"] == pytest.approx(2.0 / 3.0) and (q25["tau"], q25["gamma"], q25["temp"]) == (0.1, 0.90, 1.00)


@pytest.mark.parametrize("preset_name", ["llama2", "llama3", "qwen2.5"])
def test_covacd_step_matches_reference(preset_name: str):
    torch.manual_seed(7)
    params = covacd_run.load_config(RELEASE_DIR / "configs" / "covacd.yaml", preset_name)
    z_c = F.log_softmax(torch.randn(128), dim=-1)
    z_sub = F.log_softmax(torch.randn(6, 128), dim=-1)

    actual = covacd.covacd_step(
        z_c=z_c,
        z_sub=z_sub,
        alpha=params["alpha"],
        tau=params["tau"],
        gamma=params["gamma"],
        temp=params["temp"],
        eps=params["eps"],
        relative_top=params["relative_top"],
    )
    expected = _reference_covacd_step(
        z_c=z_c,
        z_sub=z_sub,
        alpha=params["alpha"],
        tau=params["tau"],
        gamma=params["gamma"],
        temp=params["temp"],
        eps=params["eps"],
        relative_top=params["relative_top"],
    )
    assert torch.allclose(actual, expected, atol=1e-6)
    assert int(actual.argmax()) == int(expected.argmax())


@pytest.mark.parametrize("preset_name", ["llama2", "llama3", "qwen2.5"])
def test_covacd_step_matches_bundled_golden_fixture(preset_name: str):
    fixture = json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))
    z_c = torch.tensor(fixture["z_c"], dtype=torch.float32)
    z_sub = torch.tensor(fixture["z_sub"], dtype=torch.float32)
    case = fixture["cases"][preset_name]
    params = case["params"]

    fused, routing = covacd.covacd_step(
        z_c=z_c,
        z_sub=z_sub,
        alpha=params["alpha"],
        tau=params["tau"],
        gamma=params["gamma"],
        temp=params["temp"],
        eps=params["eps"],
        relative_top=params["relative_top"],
        return_routing=True,
    )
    unmasked_idx = case["unmasked_indices"]
    expected_scores = torch.tensor(case["expected_unmasked_scores"], dtype=torch.float32)
    assert torch.allclose(fused[unmasked_idx], expected_scores, atol=1e-4)
    assert int(fused.argmax().item()) == case["expected_argmax"]
    assert routing["rein_mask"].tolist() == case["expected_rein_mask"]
    assert routing["corr_mask"].tolist() == case["expected_corr_mask"]
    assert any(routing["rein_mask"].tolist()) and any(routing["corr_mask"].tolist())


def test_covacd_step_edge_cases():
    torch.manual_seed(3)
    z_c = F.log_softmax(torch.randn(32), dim=-1)
    z_sub = F.log_softmax(torch.randn(4, 32), dim=-1)

    all_rein = covacd.covacd_step(z_c, z_sub, alpha=0.5, tau=1.5, gamma=0.4, relative_top=0.0)
    all_corr = covacd.covacd_step(z_c, z_sub, alpha=0.5, tau=-0.1, gamma=0.4, relative_top=0.0)
    assert torch.isfinite(all_rein).all()
    assert torch.isfinite(all_corr).all()

    identical = z_sub[:1].repeat(4, 1)
    out_id = covacd.covacd_step(z_c, identical, alpha=0.5, tau=0.2, gamma=0.5)
    out_one = covacd.covacd_step(z_c, z_sub[:1], alpha=0.5, tau=0.2, gamma=0.5)
    assert torch.isfinite(out_id).all() and torch.isfinite(out_one).all()

    m = covacd.relative_top_mask(z_c, relative_top=1.0, min_tokens_to_keep=2)
    assert int((~m).sum()) >= 2

    with pytest.raises(ValueError):
        covacd.covacd_step(z_c, z_sub, alpha=0.5, tau=0.2, gamma=0.5, relative_top=1.5)
    with pytest.raises(ValueError):
        covacd.covacd_step(z_c, torch.empty((0, 32)), alpha=0.5, tau=0.2, gamma=0.5)


def _tiny_llama_and_tokenizer(vocab_size: int = 256):
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        use_cache=True,
    )
    model = LlamaForCausalLM(cfg).eval()
    tok = _CharMockTokenizer(vocab_size=vocab_size)
    return model, tok


def test_generate_covacd_kv_cache_matches_uncached_step_by_step():
    model, tok = _tiny_llama_and_tokenizer()
    question = "What color is the sky?"
    passages = ["The sky is blue.", "Grass is green.", "Snow is white."]
    params = dict(alpha=1.0 / 3.0, tau=0.2, gamma=0.9, temp=1.0, eps=1e-8, relative_top=0.1)

    cached_text = covacd.generate_covacd(
        model, tok, question, passages, max_new_tokens=6, max_length=256, **params
    )

    full_prompt, view_prompts = covacd.build_prompts(question, passages)
    inputs = tok([full_prompt] + view_prompts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    cur_ids = inputs.input_ids.clone()
    cur_mask = inputs.attention_mask.clone()
    uncached_ids: list[int] = []
    with torch.no_grad():
        for _ in range(6):
            logits = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            fused = covacd.covacd_step(lp[0], lp[1:], **params)
            nxt = int(fused.argmax(dim=-1).item())
            uncached_ids.append(nxt)
            if nxt == tok.eos_token_id:
                break
            cur_ids = torch.cat([cur_ids, torch.full((cur_ids.shape[0], 1), nxt, dtype=torch.long)], dim=-1)
            cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=torch.long)], dim=-1)
    expected_text = tok.decode(uncached_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert cached_text == expected_text


def test_generate_greedy_matches_hf_generate():
    model, tok = _tiny_llama_and_tokenizer()
    question = "Capital of Japan?"
    passages = ["Tokyo is the capital of Japan."]

    actual = covacd.generate_greedy(model, tok, question, passages, max_new_tokens=6, max_length=256)
    full_prompt, _ = covacd.build_prompts(question, passages)
    enc = tok([full_prompt], truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            max_new_tokens=6,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    expected = tok.decode(
        out[0, enc.input_ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    assert actual == expected


def test_left_truncation_emits_warning():
    model, tok = _tiny_llama_and_tokenizer()
    with pytest.warns(RuntimeWarning, match="max_length=32"):
        covacd.generate_greedy(
            model, tok, "Long question?", ["A" * 200], max_new_tokens=2, max_length=32
        )


def test_exclude_step0_eos_prevents_immediate_empty_termination():
    model, tok = _tiny_llama_and_tokenizer()
    calls = {"n": 0}

    def step0_eos_hook(_mod, _inp, out):
        if calls["n"] == 0:
            out.logits[..., :] = -10.0
            out.logits[..., tok.eos_token_id] = 20.0
            out.logits[..., 65] = 19.5
        else:
            out.logits[..., :] = -10.0
            out.logits[..., tok.eos_token_id] = 20.0
        calls["n"] += 1
        return out

    h = model.register_forward_hook(step0_eos_hook)
    try:
        calls["n"] = 0
        empty_pred = covacd.generate_covacd(
            model, tok, "Q?", ["Doc."], alpha=1.0 / 3.0, tau=0.2, gamma=0.9, max_new_tokens=3, exclude_step0_eos=False
        )
        assert empty_pred == ""

        calls["n"] = 0
        nonempty_pred = covacd.generate_covacd(
            model, tok, "Q?", ["Doc."], alpha=1.0 / 3.0, tau=0.2, gamma=0.9, max_new_tokens=3, exclude_step0_eos=True
        )
        assert len(nonempty_pred) >= 1

        calls["n"] = 0
        nonempty_greedy = covacd.generate_greedy(
            model, tok, "Q?", ["Doc."], max_new_tokens=3, exclude_step0_eos=True
        )
        assert len(nonempty_greedy) >= 1
    finally:
        h.remove()


def test_run_cli_covacd_greedy_resume_and_config_mismatch_guard(tmp_path: Path):
    model, tok = _tiny_llama_and_tokenizer()
    out_covacd = tmp_path / "covacd.jsonl"
    out_greedy = tmp_path / "greedy.jsonl"
    data_path = RELEASE_DIR / "data" / "sample.jsonl"

    with (
        patch.object(covacd_run.AutoConfig, "from_pretrained", return_value=model.config),
        patch.object(covacd_run.AutoTokenizer, "from_pretrained", return_value=tok),
        patch.object(covacd_run.AutoModelForCausalLM, "from_pretrained", return_value=model),
    ):
        covacd_run.main(
            [
                "--model", "dummy-local",
                "--data", str(data_path),
                "--output", str(out_covacd),
                "--method", "covacd",
                "--preset", "llama3",
                "--limit", "2",
                "--max-new-tokens", "4",
                "--dtype", "float32",
                "--device-map", "cpu",
            ]
        )
        lines_2 = [json.loads(line) for line in out_covacd.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert [r["id"] for r in lines_2] == ["sample_0001", "sample_0002"]

        with pytest.raises(ValueError, match="Cannot --resume"):
            covacd_run.main(
                [
                    "--model", "dummy-local",
                    "--data", str(data_path),
                    "--output", str(out_covacd),
                    "--method", "covacd",
                    "--preset", "llama2",
                    "--resume",
                    "--max-new-tokens", "4",
                    "--dtype", "float32",
                    "--device-map", "cpu",
                ]
            )

        with open(out_covacd, "a", encoding="utf-8") as f:
            f.write('{"id": "sample_0003", "broken')

        covacd_run.main(
            [
                "--model", "dummy-local",
                "--data", str(data_path),
                "--output", str(out_covacd),
                "--method", "covacd",
                "--preset", "llama3",
                "--resume",
                "--max-new-tokens", "4",
                "--dtype", "float32",
                "--device-map", "cpu",
            ]
        )
        lines_3 = [json.loads(line) for line in out_covacd.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert [r["id"] for r in lines_3] == ["sample_0001", "sample_0002", "sample_0003"]

        covacd_run.main(
            [
                "--model", "dummy-local",
                "--data", str(data_path),
                "--output", str(out_greedy),
                "--method", "greedy",
                "--max-new-tokens", "4",
                "--dtype", "float32",
                "--device-map", "cpu",
            ]
        )
        greedy_lines = [json.loads(line) for line in out_greedy.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(greedy_lines) == 3


def test_evaluate_normalization_and_metrics(tmp_path: Path, capsys):
    assert evaluate.normalize_answer("The ‘1990–1995’ Plan!") == "1990 1995 plan"
    assert evaluate.normalize_text("5\u2032 6\u2033 \u2026") == "5' 6'' ..."
    assert evaluate.answer_containment("Paris", ["the", "..."]) == 0.0
    assert evaluate.answer_containment("", ["the", ""]) == 0.0

    recs = [
        {"prediction": "Madrid\nActually Barcelona", "answers": ["Barcelona", "Barca"]},
        {"prediction": "Fleming\n\nExtra words", "answers": ["Alexander Fleming"]},
        {"prediction": "", "answers": ["Paris"]},
    ]
    full_metrics = evaluate.evaluate_records(recs, first_line=False)
    line_metrics = evaluate.evaluate_records(recs, first_line=True)
    assert full_metrics == {"n": 3, "acc": 33.33, "f1": 22.22} or full_metrics["acc"] == 33.33
    assert line_metrics["acc"] == 0.0

    pred_file = tmp_path / "preds.jsonl"
    pred_file.write_text(
        json.dumps({"prediction": "Barcelona\n\nExtra text", "answers": ["Barcelona"]}) + "\n",
        encoding="utf-8",
    )
    evaluate.main([str(pred_file), "--first-line"])
    assert json.loads(capsys.readouterr().out) == {"n": 1, "acc": 100.0, "f1": 100.0}
