"""Original-style clipped completion GRPO on the pinned mlxrl engine."""

from dataclasses import dataclass

import mlx.core as mx
from mlxrl.algo.grpo import (
    GRPOAlgorithm,
    _token_loss_metrics,
    clip_ratio,
    token_importance_ratio,
)
from mlxrl.algorithm import AlgorithmLossMetrics


@dataclass(frozen=True)
class ClippedGRPO(GRPOAlgorithm):
    """Add symmetric ratio clipping to mlxrl's sequence-mean GRPO."""

    name: str = "clipped-grpo"
    loss_reduction: str = "sequence_mean"
    epsilon: float = 0.2

    @property
    def supports_token_advantages(self) -> bool:
        return False

    def compute_loss(
        self,
        policy_logprobs: mx.array,
        old_policy_logprobs: mx.array,
        reference_logprobs: mx.array,
        advantages: mx.array,
        completion_mask: mx.array,
        beta: float,
    ) -> AlgorithmLossMetrics:
        if advantages.shape != (policy_logprobs.shape[0],):
            raise ValueError("Expected one scalar advantage per completion")
        ratio = token_importance_ratio(policy_logprobs, old_policy_logprobs)
        clipped = clip_ratio(ratio, self.epsilon, self.epsilon)
        advantage = mx.stop_gradient(advantages)[:, None]
        return _token_loss_metrics(
            token_policy_gradient=-mx.minimum(ratio * advantage, clipped * advantage),
            ratio=ratio,
            policy_logprobs=policy_logprobs,
            reference_logprobs=mx.stop_gradient(reference_logprobs),
            mask=completion_mask,
            beta=beta,
            clipped_ratio=clipped,
            reduction=self.loss_reduction,
        )
