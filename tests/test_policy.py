import unittest

import torch
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, get_policy_loss_fn

from rsi.policy import ratio_clip


class ActorConfig(dict):
    clip_ratio = 0.2
    clip_ratio_low = 0.15
    clip_ratio_high = 0.25
    global_batch_info = {}


class PolicyTest(unittest.TestCase):
    def test_loss_gradient_and_metrics(self):
        self.assertIs(get_policy_loss_fn("rsi_ratio_clip"), ratio_clip)
        config = ActorConfig(clip_ratio_c=2.5)
        for dtype in (torch.float32, torch.bfloat16):
            generator = torch.Generator().manual_seed(42)
            shape = (6, 1024)
            old = -torch.rand(shape, dtype=dtype, generator=generator) * 10
            logp = (old + 1.7 * torch.randn(shape, dtype=dtype, generator=generator)).requires_grad_()
            advantage = torch.randn(shape, dtype=dtype, generator=generator)
            mask = torch.rand(shape, dtype=dtype, generator=generator) > 0.25
            for weights in (None, torch.rand(shape, dtype=dtype, generator=generator)):
                with self.subTest(dtype=dtype, weighted=weights is not None):
                    parameters = (old, logp, advantage, mask)
                    options = {"config": config, "rollout_is_weights": weights}
                    expected, expected_metrics = compute_policy_loss_vanilla(*parameters, **options)
                    actual, actual_metrics = ratio_clip(*parameters, **options)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual, logp)[0], torch.autograd.grad(expected, logp)[0],
                    )
                    self.assertEqual(actual_metrics.pop("actor/rsi_policy_kernel_active"), float(dtype == torch.float32))
                    self.assertEqual(actual_metrics, expected_metrics)
