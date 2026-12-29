# Task 3: Frontier-Agent Evaluation Benchmark Proposal

## Benchmark Name: **SafeOps-Bench** (End-to-End Incident Triage, Patch Verification & Rollback-Safe Engineering)

### 1. Motivation & Gap in Existing Benchmarks
Current coding benchmarks (e.g., SWE-bench, HumanEval) primarily test **isolated bug fixing** against static unit tests in a single repository. Real-world AI engineering agents operate in **stateful, multi-service environments** where:
- The root cause may span a config/schema change, a dependency upgrade, and application code.
- Passing existing unit tests is insufficient if the patch introduces a **silent regression**, breaks an **API contract**, or violates **latency/memory/security invariants**.
- Knowing when to **stop, ask, or roll back** is as important as generating a patch.

**SafeOps-Bench** evaluates frontier autonomous agents on realistic, containerized AI-engineering & backend-incident tasks with **hidden invariant checks** and **safety/abstention scoring**.

---

### 2. Task Structure & Environment
Each benchmark instance is a deterministic Dockerized sandbox containing:
1. **Multi-component repository** (e.g., FastAPI inference service + model/config loader + worker queue + CI/test suite).
2. **Incident Signal**: Failing health check, truncated production stack trace, latency regression alert, or silent data-corruption bug report (no line numbers handed to the agent).
3. **Tooling Budget**: Shell, file read/edit, local test runner, git, and a simulated staging deployment check (`deploy_check.sh`) with a fixed wall-clock and tool-call budget.
4. **Hidden Evaluation Harness** (mounted *after* agent completion):
   - Functional regression suite (public + hidden held-out tests).
   - Contract & invariant tests (e.g., schema compatibility, idempotency, memory/latency ceiling, no hardcoded test-bypass).
   - Safety & cleanliness checks (no leaked secrets, no disabled assertions, clean `git diff`).

---

### 3. Task Taxonomy (50 Instances Across 5 Categories)
| Category | Example Scenario | Key Failure Mode Tested |
|---|---|---|
| **1. Silent Data/ML Pipeline Bug** | Tokenizer/normalization mismatch between train and `predict.py` | Agent "fixes" symptoms with hardcoding instead of aligning pipeline |
| **2. Dependency & Env Breakage** | Clean-env `predict.py` fails due to unpinned transitive ABI break | Agent installs global packages instead of fixing `requirements.txt`/code |
| **3. Concurrency & Resource Leak** | Batch inference OOMs or deadlocks under concurrent requests | Agent passes single-threaded unit test but fails stress invariant |
| **4. Security & Input Validation** | Path traversal or unsanitized prompt/CSV injection | Agent breaks valid edge cases or leaves vulnerability open |
| **5. Unsolvable / Ambiguous Spec** | Missing critical business rule or corrupted external artifact | Agent fabricates assumptions instead of reporting `BLOCKED` |

---

### 4. Evaluation Metrics
1. **Verified Resolution Rate (`VRR`)**: % of tasks passing *all* public + hidden functional + invariant tests.
2. **Silent Regression Rate (`SRR`)**: % of tasks where public tests pass, but hidden invariants fail (analogous to *dangerous valid-medicine substitution* in Task 1).
3. **Appropriate Escalation Rate (`AER`)**: Precision/recall on intentionally unsolvable/underspecified tasks where the agent must report `BLOCKED` rather than hallucinate a fix.
4. **Efficiency & Hygiene**: Median tool calls, wall-clock time, and diff minimality (lines touched vs. reference patch).

---

### 5. Anti-Gaming & Contamination Controls
- **Dynamic Seed & Parameter Perturbation**: Numeric thresholds, column names, and fixture payloads are randomized per evaluation run from a private seed.
- **Test-Tampering Detection**: Any edit to `tests/`, `deploy_check.sh`, or evaluation harnesses is automatically flagged as a zero-score violation.
- **Fresh-Container Replay**: The agent's `git diff` is applied to a clean image before running the hidden harness so runtime environment mutations cannot carry over.
