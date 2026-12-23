# CoVaCD

Reference implementation of **CoVaCD** (*Decision-Level Fusion of Predictive Subviews for Multi-Document Retrieval-Augmented Generation*).

CoVaCD is a training-free decoding method for multi-document RAG. At each decoding step, it evaluates query-only and document-conditioned predictive subviews alongside the full-context prediction on a single frozen generator, scores them via token-level entropy and Jensen-Shannon divergence, and partitions them into weighted reinforcement and contrastive-correction groups.

## Installation

```bash
pip install -r requirements.txt
```

## Quickstart

Input files use UTF-8 `.jsonl` format with `id`, `question`, `answers`, and `passages` fields (see [`data/sample.jsonl`](data/sample.jsonl) and [`data/README.md`](data/README.md)).

```bash
# Run CoVaCD
python run.py \
  --model meta-llama/Meta-Llama-3-8B \
  --preset llama3 \
  --method covacd \
  --data data/sample.jsonl \
  --output outputs/sample_covacd.jsonl

# Run full-context greedy decoding
python run.py \
  --model meta-llama/Meta-Llama-3-8B \
  --method greedy \
  --data data/sample.jsonl \
  --output outputs/sample_greedy.jsonl

# Evaluate predictions (ACC and token-level F1)
python evaluate.py outputs/sample_covacd.jsonl
```

## Model-Family Presets

Default presets in [`configs/covacd.yaml`](configs/covacd.yaml):

| Preset | Model Family | $\alpha$ | $\tau$ | $\gamma$ | $T_r$ | $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `llama2` | Llama-2 | $1/3$ | $0.3$ | $0.10$ | $0.10$ | $0.10$ |
| `llama3` | Llama-3 / 3.2 | $1/3$ | $0.2$ | $0.90$ | $1.00$ | $0.10$ |
| `qwen2.5` | Qwen-2.5 | $2/3$ | $0.1$ | $0.90$ | $1.00$ | $0.10$ |

## License

Released under the [MIT License](LICENSE).
