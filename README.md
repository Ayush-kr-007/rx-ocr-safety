# Handwritten Prescription Medicine-Name Recognition

End-to-end open-weight handwritten prescription recognition system with safety-aware lexicon post-processing, RL reward & reward-hacking test suite, and a frontier-agent evaluation benchmark proposal.

## Task 1: Open-Weight Model Comparison (Held-Out Validation Split, $N = 741$)

Results from [res/comparison_results.json](res/comparison_results.json) (post-processed with `fuzzy_cutoff=80.0` against the training lexicon):

| Model | CER ↓ | WER ↓ | Exact-Match ↑ | Dangerous Sub Rate ↓ | Avg Latency (ms) ↓ |
|---|---:|---:|---:|---:|---:|
| **`parseq` (Selected)** | **0.2693** | **0.4234** | **60.86%** | **32.39%** | **30.82** |
| `qwen2_vl_2b` | 0.2869 | 0.4474 | 57.89% | 36.17% | 396.00 |
| `trocr_large_handwritten` | 0.4071 | 0.7392 | 44.94% | 37.79% | 216.61 |
| `trocr_base_handwritten` | 0.5200 | 0.8983 | 36.84% | 45.21% | 115.29 |

- **Key Safety Finding:** Raw `parseq` achieved `5.40%` dangerous substitution rate (`33.20%` exact match), while naive fuzzy snapping (`cutoff=80.0`) raised exact match to `60.86%` at the cost of increasing dangerous valid-medicine substitutions to `32.39%`.
- **Test Set (`Test_Set_500`, $N = 486$, 34.98% unseen labels):** `exact_match = 43.21%`, `CER = 0.2823`, `WER = 0.5927`, `dangerous_substitution_rate = 28.60%` ([res/preds.csv](res/preds.csv)).

## Task 2: Safety-Aware RL Environment & Reward-Hacking Tests
- **Environment & Reward:** [src/rx_ocr/rl/environment.py](src/rx_ocr/rl/environment.py) & [src/rx_ocr/rl/reward.py](src/rx_ocr/rl/reward.py)
  - Ordering invariant: `exact_match (+1.0) > abstain (-0.1) > invalid_oov (-0.5 to -0.2) > format_violation (-1.0) > dangerous_substitution (-5.0)` with zero partial CER credit on dangerous substitutions.
- **Reward-Hacking Suite:** [src/rx_ocr/rl/reward_hacking_tests.py](src/rx_ocr/rl/reward_hacking_tests.py) (6/6 adversarial checks passing).
- **Proposed Fine-Tuning Pipeline:** [docs/RL_PIPELINE.md](docs/RL_PIPELINE.md) (SFT + GRPO/RLOO with KL anchoring).

## Task 3: Frontier-Agent Evaluation Benchmark
- **SafeOps-Bench:** [docs/FRONTIER_BENCHMARK_PROPOSAL.md](docs/FRONTIER_BENCHMARK_PROPOSAL.md)

## Running `predict.py` (Clean Environment)

Bundled weights for the selected `parseq` model are included in [weights/best_model](weights/best_model) (`parseq_repo/` + `parseq_state.pt`).

```bash
pip install -r requirements.txt
python predict.py --images DIR --lexicon FILE --out preds.csv
```

## Verification Commands

```bash
python -m unittest discover -s tests -v
python -m rx_ocr.rl.reward_hacking_tests
```
