"""Hand-calculated advantage, loss, sampling, and masking checks."""

import json
import math
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlxrl.algo.grpo import approximate_kl
from mlxrl.policy.logprobs import prepare_completion_logprob_inputs
from mlxrl.sampling import sampler_logprobs

from grpo.objective import ClippedGRPO
from grpo.rewards import QUESTIONS, verified_answer


class FoundationMathTests(unittest.TestCase):
    def test_population_advantages_and_tied_group(self):
        rewards = mx.array([1.0, 0.0, 1.0, 0.0, 3.0, 3.0, 3.0, 3.0])
        actual = ClippedGRPO().compute_advantages(rewards, group_structure=4)
        expected = 0.5 / math.sqrt(0.25 + 1e-8)
        np.testing.assert_allclose(actual.tolist(), [expected, -expected] * 2 + [0] * 4)

    def test_symmetric_clipping_sequence_mean_and_kl(self):
        # The first sequence has two real tokens: a positive A with ratios 1.5 and 0.5.
        # The second has one: a negative A with ratio 0.5. Its second slot is padding.
        old = mx.log(mx.array([[0.4, 0.4], [0.4, 0.9]]))
        current = mx.log(mx.array([[0.6, 0.2], [0.2, 0.1]]))
        reference = mx.log(mx.array([[0.3, 0.2], [0.4, 0.9]]))
        mask = mx.array([[1.0, 1.0], [1.0, 0.0]])
        advantages = mx.array([1.0, -1.0])
        metrics = ClippedGRPO().compute_loss(current, old, reference, advantages, mask, 0.1)
        expected_pg = (-(1.2 + 0.5) / 2 + 0.8) / 2
        expected_kl = ((0.5 - math.log(0.5) - 1) / 2 + (2 - math.log(2) - 1)) / 2
        self.assertAlmostEqual(float(metrics.policy_gradient_loss), expected_pg, places=6)
        self.assertAlmostEqual(float(metrics.kl), expected_kl, places=6)
        self.assertAlmostEqual(float(metrics.loss), expected_pg + 0.1 * expected_kl, places=6)
        self.assertAlmostEqual(float(metrics.clip_fraction), 1.0, places=6)
        self.assertEqual(float(approximate_kl(current, current).sum()), 0.0)

    def test_reward_gradient_with_zero_beta_and_frozen_references(self):
        algo = ClippedGRPO()
        old = mx.array([[-1.0], [-1.0]])
        mask = mx.ones((2, 1))
        def loss(policy, reference, advantages):
            return algo.compute_loss(policy, old, reference, advantages, mask, 0.0).loss
        gradient = mx.grad(loss, argnums=0)
        np.testing.assert_allclose(
            gradient(old, old, mx.array([1.0, -1.0])).tolist(), [[-0.5], [0.5]]
        )
        np.testing.assert_array_equal(
            gradient(old, old, mx.zeros(2)).tolist(), [[0.0], [0.0]]
        )
        frozen = mx.grad(
            lambda a, b: algo.compute_loss(old, a, b, mx.ones(2), mask, 0.1).loss,
            argnums=(0, 1),
        )
        for field in frozen(old, old - 0.1):
            np.testing.assert_array_equal(field.tolist(), [[0.0], [0.0]])

    def test_prompt_eos_and_padding_alignment(self):
        # EOS and the pad token deliberately share ID 9.
        inputs = prepare_completion_logprob_inputs(
            [(4, 5, 6), (3, 2)], [(7, 9), (9,)], pad_token_id=9
        )
        self.assertEqual(inputs.gather_indices.tolist(), [[2, 3], [1, 0]])
        self.assertEqual(inputs.mask.tolist(), [[1.0, 1.0], [1.0, 0.0]])
        self.assertEqual(inputs.target_ids.tolist(), [[5, 6, 7, 9], [2, 9, 9, 9]])

    def test_full_support_sampler_law(self):
        logprobs = mx.log(mx.array([[0.25, 0.5, 0.25]]))
        actual = sampler_logprobs(logprobs, temperature=1.0, top_p=1.0, min_p=0.0, top_k=0)
        np.testing.assert_allclose(mx.exp(actual).tolist(), [[0.25, 0.5, 0.25]], atol=1e-7)

    def test_deterministic_verifier(self):
        self.assertEqual(verified_answer(QUESTIONS[0], " 12\n"), 1.0)
        self.assertEqual(verified_answer(QUESTIONS[0], "13"), 0.25)
        self.assertEqual(verified_answer(QUESTIONS[0], "The answer is 12"), 0.0)


class MlxrlEngineTests(unittest.TestCase):
    def test_tiny_olmo2_fixture_gradient_and_frozen_state(self):
        self.check_tiny_olmo2(quantized=False)

    def test_tiny_q4_olmo2_fixture_gradient_and_reload(self):
        self.check_tiny_olmo2(quantized=True)

    def check_tiny_olmo2(self, quantized):
        # Random tiny model, deliberately independent from the actual SFT smoke test.
        from mlx import nn
        from mlx.utils import tree_flatten
        from mlx_lm.models.olmo2 import Model, ModelArgs
        from mlxrl.policy.model import LoRAConfig, inject_lora_adapters
        from mlxrl.rollout.naive import Completion, generate_completion
        from mlxrl.train.grpo import batch_from_rollouts, optimizer_step
        from grpo.smoke import (
            FloatLogitPolicy, MeasuredAdam, SAMPLING, adapter_delta, frozen_fingerprint,
            snapshot_adapters, verify_probabilities,
        )

        class TokenizerFixture:
            def decode(self, tokens):
                return " ".join(map(str, tokens))

        def new_fixture():
            mx.random.seed(84771)
            core = Model(ModelArgs(
                model_type="olmo2", hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, rms_norm_eps=1e-6,
                vocab_size=64, tie_word_embeddings=False,
            ))
            if quantized:
                nn.quantize(core, group_size=32, bits=4)
            inject_lora_adapters(core, LoRAConfig(
                rank=2, scale=4.0, target_suffixes=("q_proj", "v_proj")
            ))
            core.freeze()
            core.unfreeze(keys=["lora_a", "lora_b"])
            policy = FloatLogitPolicy(core)
            policy.eval()
            return policy

        policy = new_fixture()
        tokenizer = TokenizerFixture()
        completions = []
        rewards = []
        started = time.perf_counter()
        for index in range(4):
            sampler = []
            tokens, logprobs, text = generate_completion(
                policy, tokenizer, [1, 2, 3], SAMPLING, frozenset({63}), sampler
            )
            completions.append(Completion(0, index, (1, 2, 3), tokens, logprobs, text, tuple(sampler)))
            rewards.append(sum(tokens) / (63 * len(tokens)))
        rollout_seconds = time.perf_counter() - started
        self.assertGreater(max(rewards), min(rewards))
        algorithm = ClippedGRPO()
        batch = batch_from_rollouts(policy, completions, rewards, 4, 0, algorithm)
        batch, parity = verify_probabilities(policy, batch, completions, 0)
        self.assertLess(parity["sampler_vs_old_teacher_max_abs_logprob_error"], 1e-4)

        frozen_hash = frozen_fingerprint(policy)
        probe_ids = mx.array([[1, 2, 3]])
        features = np.array(policy.reference_hidden_states(probe_ids))
        before = snapshot_adapters(policy)
        zero = MeasuredAdam(learning_rate=1e-3)
        tied = replace(batch, advantages=mx.zeros_like(batch.advantages))
        optimizer_step(policy, zero, tied, 0.0, 0, algorithm, micro_batch_size=1)
        self.assertEqual(zero.last_gradient_norm, 0.0)
        self.assertEqual(adapter_delta(before, snapshot_adapters(policy)), 0.0)

        optimizer = MeasuredAdam(learning_rate=1e-3)
        started = time.perf_counter()
        optimizer_step(policy, optimizer, batch, 0.0, 0, algorithm, micro_batch_size=1)
        optimizer_seconds = time.perf_counter() - started
        self.assertGreater(optimizer.last_gradient_norm, 0.0)
        delta = adapter_delta(before, snapshot_adapters(policy))
        self.assertGreater(delta, 0.0)
        self.assertEqual(frozen_fingerprint(policy), frozen_hash)
        np.testing.assert_array_equal(np.array(policy.reference_hidden_states(probe_ids)), features)
        trained_probe = np.array(policy(probe_ids))

        with tempfile.TemporaryDirectory(prefix="curialign-grpo-fixture-") as tmp:
            checkpoint = str(Path(tmp) / "adapter.safetensors")
            mx.save_safetensors(checkpoint, dict(tree_flatten(policy.trainable_parameters())))
            reloaded = new_fixture()
            reloaded.load_weights(checkpoint, strict=False)
            self.assertEqual(frozen_fingerprint(reloaded), frozen_hash)
            self.assertEqual(adapter_delta(snapshot_adapters(policy), snapshot_adapters(reloaded)), 0.0)
            np.testing.assert_array_equal(np.array(reloaded(probe_ids)), trained_probe)
        print("Tiny random fixture:", json.dumps({
            "quantized": quantized, "rewards": rewards, "nonzero_gradient_norm": optimizer.last_gradient_norm,
            "zero_advantage_gradient_norm": zero.last_gradient_norm, "max_adapter_delta": delta,
            "frozen_sha256": frozen_hash, "reload_logits_exact": True,
            "rollout_tokens": sum(len(c.completion_tokens) for c in completions),
            "rollout_seconds": rollout_seconds, "optimizer_seconds": optimizer_seconds,
            "sampler_parity": parity,
        }))


if __name__ == "__main__":
    unittest.main()
