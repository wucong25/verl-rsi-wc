"""Opt-in verl dual-clip PPO objective with clipping in ratio space."""

from functools import partial

import torch
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla, register_policy_loss

try:
    from verl.utils.torch_functional import masked_mean
except ModuleNotFoundError:  # newer verl moved torch helpers under utils.tensor
    from verl.utils.tensor.torch_functional import masked_mean

from rsi.runtime.ppo_kernel import GENOMES, clipped_loss


@register_policy_loss("rsi_ratio_clip")
def ratio_clip(
    old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean",
    config=None, rollout_is_weights=None, *, genome="split-mul",
):
    if config is None:
        raise ValueError("actor configuration is required")
    if any(value.dtype != torch.float32 for value in (old_log_prob, log_prob, advantages)):
        # Rounding in reduced precision changes the ties in verl's loss-space clipping.
        loss, metrics = compute_policy_loss_vanilla(
            old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config,
            rollout_is_weights,
        )
        return loss, {**metrics, "actor/rsi_policy_kernel_active": 0.0}
    low = config.clip_ratio if config.clip_ratio_low is None else config.clip_ratio_low
    high = config.clip_ratio if config.clip_ratio_high is None else config.clip_ratio_high
    dual = config.get("clip_ratio_c", 3.0)
    if dual <= 1:
        raise ValueError("dual clipping bound must exceed one")
    delta = (log_prob - old_log_prob).clamp(-20, 20)
    ratio = delta.exp()
    negative = advantages < 0
    loss, single = clipped_loss(ratio, advantages, low, high, dual, genome)
    if rollout_is_weights is not None:
        loss = loss * rollout_is_weights
    with torch.no_grad():
        clipped = -advantages * ratio.clamp(1 - low, 1 + high)
        metrics = {
            "actor/rsi_policy_kernel_active": 1.0,
            "actor/pg_clipfrac": masked_mean((clipped > -advantages * ratio).float(), response_mask).item(),
            "actor/ppo_kl": masked_mean(-delta, response_mask).item(),
            "actor/pg_clipfrac_lower": masked_mean(
                (-advantages * single > -advantages * dual) * negative.float(), response_mask,
            ).item(),
        }
    return agg_loss(
        loss_mat=loss, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info,
    ), metrics


for genome in GENOMES:
    register_policy_loss(f"rsi_{genome}")(partial(ratio_clip, genome=genome))
