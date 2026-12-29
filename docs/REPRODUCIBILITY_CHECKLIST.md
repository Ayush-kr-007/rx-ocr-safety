# Reproducibility Checklist

Use this checklist before finalizing the submission:

## 1. Environment & Dependencies
- [ ] Pin exact package versions in `requirements.txt` (`pip freeze` from the clean environment).
- [ ] Verify `predict.py` runs in a fresh virtual environment / clean container with only `requirements.txt` installed.
- [ ] Confirm no paid APIs or external network calls are required during `predict.py` execution.

## 2. Determinism & Seeds
- [ ] Fixed global random seed (`seed: 42` in `configs/default.yaml`) for `random`, `numpy`, and `torch`.
- [ ] Deterministic decoding (`do_sample=False`, greedy or fixed-beam search) used for validation comparison and `predict.py`.
- [ ] Held-out validation split is generated deterministically and saved/logged so all candidate models are evaluated on the exact same validation samples.

## 3. Data & Lexicon Integrity
- [ ] Dataset inspection report generated and saved (image counts, corrupt files, class distribution, lexicon overlap).
- [ ] No data leakage between training and validation splits (check for duplicate images or writer/patient IDs if present).
- [ ] Consistent text normalization applied identically across training, validation evaluation, and lexicon matching.

## 4. Model Weights & Submission Bundle
- [ ] Selected model weights are saved locally inside `weights/` (no runtime download required if offline).
- [ ] `predict.py` default `--weights` path points to the bundled weights directory.
- [ ] Tested exact required CLI invocation:
  ```bash
  python predict.py --images DIR --lexicon FILE --out preds.csv
  ```
- [ ] Verified `preds.csv` has expected columns (`image,prediction`), non-empty rows matching all images in `DIR`, and UTF-8 encoding.

## 5. RL Reward & Safety Verification
- [ ] All reward-hacking tests pass (`python -m rx_ocr.rl.reward_hacking_tests`).
- [ ] Dangerous valid-medicine substitution rate is explicitly reported alongside CER, WER, and Exact-Match Accuracy.
