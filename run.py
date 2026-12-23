"""CLI entry point for CoVaCD and full-context greedy decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import torch
import yaml
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from covacd import generate_covacd, generate_greedy
from evaluate import evaluate_records

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "covacd.yaml"

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_config(config_path: str | Path, preset: str) -> dict[str, Any]:
    """Load default settings merged with a model-family preset."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    params = dict(cfg["defaults"])
    params.update(cfg["presets"][preset])
    return params


def file_sha256(path: Path) -> str:
    """Compute SHA-256 digest of an input file to verify safe resumption."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_examples(data_path: str | Path, limit: int | None = None) -> list[dict]:
    """Load UTF-8 JSONL examples and verify ID uniqueness when IDs are supplied."""
    with open(data_path, "r", encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    if limit is not None:
        examples = examples[:limit]
    seen_ids: set[str] = set()
    for ex in examples:
        ex_id = ex.get("id", ex.get("example_id"))
        if ex_id is not None:
            key = str(ex_id)
            if key in seen_ids:
                raise ValueError(f"Duplicate example id {key!r} found in {data_path}")
            seen_ids.add(key)
    return examples


def _load_existing_records(out_path: Path) -> list[dict]:
    """Read valid completed JSONL prefix lines when resuming."""
    if not out_path.exists():
        return []
    records: list[dict] = []
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError:
                break
    return records


def prepare_resume_state(
    out_path: Path,
    examples: list[dict],
    run_meta: dict[str, Any],
    resume: bool,
) -> tuple[list[dict], list[dict], str]:
    """Validate config metadata and compute remaining examples for resumption."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_name(out_path.name + ".meta.json")

    if resume and out_path.exists():
        if out_path.stat().st_size > 0 and not meta_path.exists():
            raise ValueError(
                f"Cannot --resume {out_path}: missing metadata file {meta_path}. "
                "Use a new --output path or remove the unverified file."
            )
        if meta_path.exists():
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in (
                "method",
                "model",
                "data_sha256",
                "params",
                "dtype",
                "load_in_4bit",
                "exclude_step0_eos",
            ):
                if saved_meta.get(key) != run_meta.get(key):
                    raise ValueError(
                        f"Cannot --resume {out_path}: mismatch in {key!r} "
                        f"(saved={saved_meta.get(key)!r} vs current={run_meta.get(key)!r}). "
                        "Use a new --output path for a different configuration."
                    )
        results = _load_existing_records(out_path)
        if len(results) > len(examples):
            raise ValueError(
                f"Cannot --resume {out_path}: existing output has {len(results)} records, "
                f"exceeding current input selection ({len(examples)}; check --limit)."
            )
        with open(out_path, "w", encoding="utf-8") as prefix_f:
            for rec in results:
                prefix_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        meta_path.write_text(json.dumps(run_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        completed_ids = {str(r["id"]) for r in results if r.get("id") is not None}
        if completed_ids and all(ex.get("id", ex.get("example_id")) is not None for ex in examples):
            remaining = [
                ex for ex in examples if str(ex.get("id", ex.get("example_id"))) not in completed_ids
            ]
        else:
            remaining = examples[len(results) :]
        return results, remaining, "a"

    meta_path.write_text(json.dumps(run_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return [], examples, "w"


def load_model_and_tokenizer(
    model_id: str,
    dtype_name: str,
    device_map: str,
    max_length: int,
    load_in_4bit: bool = False,
):
    """Load HuggingFace causal LM and left-padded tokenizer."""
    torch_dtype = DTYPE_MAP[dtype_name]
    bnb_config = None
    model_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(model_config, "max_seq_len"):
        model_config.max_seq_len = max_length

    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        if getattr(model_config, "pretraining_tp", 1) > 1:
            model_config.pretraining_tp = 1

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        padding_side="left",
        truncation_side="left",
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "config": model_config,
        "dtype": torch_dtype,
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if bnb_config is not None:
        load_kwargs["quantization_config"] = bnb_config

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CoVaCD or greedy decoding on QA JSONL inputs.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--data", required=True, help="Input .jsonl path")
    parser.add_argument("--output", required=True, help="Output .jsonl path")
    parser.add_argument("--method", choices=["covacd", "greedy"], default="covacd")
    parser.add_argument("--preset", choices=["llama2", "llama3", "qwen2.5"], default="llama3")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML hyperparameter config")
    parser.add_argument("--alpha", type=float, default=None, help="Override JSD weight alpha")
    parser.add_argument("--tau", type=float, default=None, help="Override partition threshold tau")
    parser.add_argument("--gamma", type=float, default=None, help="Override contrastive weight gamma")
    parser.add_argument("--temp", type=float, default=None, help="Override group softmax temperature T_r")
    parser.add_argument("--relative-top", type=float, default=None, help="Override relative-top threshold rho")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max new tokens")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N examples")
    parser.add_argument("--resume", action="store_true", help="Resume from verified existing output prefix")
    parser.add_argument("--load-in-4bit", action="store_true", help="Optional 4-bit quantization via bitsandbytes")
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="bfloat16", help="Model dtype (default: bfloat16)")
    parser.add_argument("--device-map", default="auto", help="Transformers device_map value")
    parser.add_argument("--first-line", action="store_true", help="Evaluate only the first non-empty line for summary metrics")
    parser.add_argument("--exclude-step0-eos", action="store_true", help="Exclude EOS at the initial decoding step")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    params = load_config(args.config, args.preset)
    for key in ("alpha", "tau", "gamma", "temp", "relative_top", "max_new_tokens"):
        val = getattr(args, key)
        if val is not None:
            params[key] = val

    data_path = Path(args.data)
    examples = load_jsonl_examples(data_path, limit=args.limit)

    out_path = Path(args.output)
    run_meta = {
        "method": args.method,
        "model": args.model,
        "preset": args.preset,
        "dtype": args.dtype,
        "load_in_4bit": bool(args.load_in_4bit),
        "exclude_step0_eos": bool(args.exclude_step0_eos),
        "limit": args.limit,
        "data_name": data_path.name,
        "data_sha256": file_sha256(data_path),
        "params": params if args.method == "covacd" else {
            "max_new_tokens": params["max_new_tokens"],
            "max_length": params["max_length"],
        },
    }
    results, remaining, file_mode = prepare_resume_state(out_path, examples, run_meta, resume=args.resume)

    model, tokenizer = load_model_and_tokenizer(
        model_id=args.model,
        dtype_name=args.dtype,
        device_map=args.device_map,
        max_length=params["max_length"],
        load_in_4bit=args.load_in_4bit,
    )

    with open(out_path, file_mode, encoding="utf-8") as out_f:
        for ex in tqdm(remaining, desc=args.method):
            question = ex.get("question") or ex["query"]
            passages = ex["passages"]
            if args.method == "covacd":
                pred = generate_covacd(
                    model,
                    tokenizer,
                    question,
                    passages,
                    alpha=params["alpha"],
                    tau=params["tau"],
                    gamma=params["gamma"],
                    temp=params["temp"],
                    eps=params["eps"],
                    relative_top=params["relative_top"],
                    max_new_tokens=params["max_new_tokens"],
                    max_length=params["max_length"],
                    exclude_step0_eos=args.exclude_step0_eos,
                )
            else:
                pred = generate_greedy(
                    model,
                    tokenizer,
                    question,
                    passages,
                    max_new_tokens=params["max_new_tokens"],
                    max_length=params["max_length"],
                    exclude_step0_eos=args.exclude_step0_eos,
                )

            rec = {
                "id": ex.get("id", ex.get("example_id")),
                "question": question,
                "answers": ex.get("answers", []),
                "prediction": pred,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            results.append(rec)

    if any(r.get("answers") for r in results):
        print(json.dumps(evaluate_records(results, first_line=args.first_line), indent=2))


if __name__ == "__main__":
    main()
