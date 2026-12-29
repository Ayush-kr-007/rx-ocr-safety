# Proposed RL Fine-Tuning Pipeline (Task 2)

## 1. Problem Formulation
We model handwritten medicine-name recognition as a **single-step contextual bandit** (`PrescriptionRLEnv`):
- **State ($s$)**: Input prescription image $x$ (and optional lexicon constraint).
- **Action ($a$)**: Token sequence $y$ representing either a medicine name or `ABSTAIN`.
- **Reward ($R(y, y^*)$)**: Computed by `compute_reward()` using the ground-truth label $y^*$ and valid medicine lexicon $\mathcal{L}$.

## 2. Safety-First Reward Hierarchy
To align optimization with clinical safety:
$$R(\text{exact match}) > R(\text{abstain}) > R(\text{OOV near-miss}) > R(\text{format violation}) > R(\text{dangerous substitution})$$

With default values (`RewardConfig`):
- Exact match: `+1.0`
- Abstain (`ABSTAIN`): `-0.1`
- Invalid OOV near-miss: `-0.5 + 0.3 * (1 - CER)` (bounded in `[-0.5, -0.2]`)
- Format violation (newlines, chatty wrappers, length padding): `-1.0`
- Dangerous valid-medicine substitution ($y \neq y^* \land y \in \mathcal{L}$): `-5.0` (**zero partial CER credit**)

## 3. Proposed Training Algorithm (Free Compute Friendly)
1. **Stage 1 — Supervised Fine-Tuning (SFT)**:
   - Fine-tune the selected open-weight backbone (e.g., TrOCR-base/large or Qwen2-VL-2B with LoRA) on the training split using standard cross-entropy loss.
   - This establishes strong character recognition before RL exploration.
2. **Stage 2 — Group Relative Policy Optimization (GRPO) / RLOO**:
   - For each training image $x$, sample $G$ candidate transcriptions $\{y_1, \dots, y_G\}$ (e.g., $G=4$ or $8$ with temperature $0.7$ / top-p $0.95$).
   - Score each candidate with `compute_reward(y_i, y^*, lexicon)`.
   - Compute group-normalized advantage $A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon}$ (no separate critic network needed, fitting comfortably on a free T4/P100 GPU).
   - Optimize policy with clipped surrogate objective + KL penalty ($\beta = 0.05$) against the frozen SFT reference policy:
     $$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}\left[\min\left(\rho_i A_i, \text{clip}(\rho_i, 1-\epsilon, 1+\epsilon) A_i\right)\right] + \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{SFT}})$$

## 4. Mitigating Reward Hacking
- **Always-abstain collapse**: Prevented by $R(\text{exact}) = +1.0 \gg R(\text{abstain}) = -0.1$ and KL anchoring to the SFT policy.
- **High-prior guessing**: Guessing a frequent wrong medicine incurs `-5.0`, making blind guessing strictly worse than abstaining (`-0.1`).
- **Prefix/CER gaming**: Dangerous substitutions receive `-5.0` with no partial CER credit.
- **Verbose/padding gaming**: Caught by `has_format_violation()` (`-1.0`).
