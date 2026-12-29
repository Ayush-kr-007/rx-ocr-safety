"""Contextual-bandit RL environment for prescription medicine-name recognition."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rx_ocr.data.lexicon import MedicineLexicon
from rx_ocr.rl.reward import RewardBreakdown, RewardConfig, compute_reward


@dataclass
class Observation:
    """Single-step environment observation."""

    sample_idx: int
    image_path: Path
    lexicon_size: int


@dataclass
class StepResult:
    """Output of taking one transcription action in PrescriptionRLEnv."""

    reward: float
    done: bool
    breakdown: RewardBreakdown


class PrescriptionRLEnv:
    """Single-step RL environment for GRPO / PPO / RLOO fine-tuning.

    Each episode presents one handwritten prescription image. The policy emits
    a candidate medicine name (or 'ABSTAIN'), and the environment returns the
    safety-aware reward.
    """

    def __init__(
        self,
        samples: List[Tuple[Path, str]],
        lexicon: MedicineLexicon,
        reward_config: Optional[RewardConfig] = None,
        seed: int = 42,
    ) -> None:
        if not samples:
            raise ValueError("PrescriptionRLEnv requires at least one (image_path, label) sample.")
        self.samples = samples
        self.lexicon = lexicon
        self.reward_config = reward_config or RewardConfig()
        self._rng = random.Random(seed)
        self._current_idx: Optional[int] = None

    def reset(self, sample_idx: Optional[int] = None) -> Observation:
        """Select a sample (random if sample_idx is None) and return its observation."""
        if sample_idx is None:
            self._current_idx = self._rng.randrange(len(self.samples))
        else:
            if not (0 <= sample_idx < len(self.samples)):
                raise IndexError(f"sample_idx {sample_idx} out of range [0, {len(self.samples)})")
            self._current_idx = sample_idx

        img_path, _ = self.samples[self._current_idx]
        return Observation(
            sample_idx=self._current_idx,
            image_path=img_path,
            lexicon_size=len(self.lexicon),
        )

    def step(self, action_text: str) -> StepResult:
        """Evaluate the policy's predicted string against the ground-truth label."""
        if self._current_idx is None:
            raise RuntimeError("Environment must be reset() before calling step().")

        _, reference = self.samples[self._current_idx]
        breakdown = compute_reward(
            prediction=action_text,
            reference=reference,
            lexicon=self.lexicon,
            config=self.reward_config,
        )
        return StepResult(reward=breakdown.total_reward, done=True, breakdown=breakdown)

    def evaluate_policy_rollouts(self, predictions: List[str]) -> Dict[str, float]:
        """Score a full pass of predictions aligned with self.samples."""
        if len(predictions) != len(self.samples):
            raise ValueError("Predictions length must match number of samples.")
        rewards: List[float] = []
        outcomes: Dict[str, int] = {}
        for idx, pred in enumerate(predictions):
            self.reset(sample_idx=idx)
            res = self.step(pred)
            rewards.append(res.reward)
            outcomes[res.breakdown.outcome] = outcomes.get(res.breakdown.outcome, 0) + 1

        n = len(rewards)
        return {
            "mean_reward": round(sum(rewards) / n, 6),
            "dangerous_sub_rate": round(outcomes.get("dangerous_substitution", 0) / n, 6),
            "abstain_rate": round(outcomes.get("abstain", 0) / n, 6),
            "exact_match_rate": round(outcomes.get("exact_match", 0) / n, 6),
        }
