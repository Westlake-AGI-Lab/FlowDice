"""CPU checks for the spectral adapter, ES update and Euler rollouts."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from flowdice.es_engines import ParameterSpace, StepProposal, estimate_step_update, sample_directions  # noqa: E402
from flowdice.fewstep_rollout import fewstep_rollout_to_01  # noqa: E402
from flowdice.fewstep_steering import FOUR_STEP_SIGMAS, FastCFG1SVF, SD3FewStepSteering  # noqa: E402
from flowdice.rollout_engine import euler_step  # noqa: E402
from flowdice.training import update_schedule  # noqa: E402


class TestFlowDiceCore(unittest.TestCase):
    def test_svf_zero_init_and_exact_merge_equivalence(self) -> None:
        torch.manual_seed(0)
        d_out, d_in, r, k = 32, 24, 12, 4
        W = torch.randn(d_out, d_in)
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        V_r = Vh[:r].T.contiguous()  # [d_in, r]
        U_sigma_r = (U[:, :r] * S[:r].unsqueeze(0)).T.contiguous()  # [r, d_out]

        mod = FastCFG1SVF(rank=r, device=torch.device("cpu"), time_bins=1, mix_rank=k)
        x = torch.randn(3, 5, d_in)
        late = torch.zeros(3, dtype=torch.long)

        # Zero initialization -> exact zero delta
        delta0 = mod.forward_delta(x, V_r, U_sigma_r, late)
        self.assertTrue(torch.allclose(delta0, torch.zeros_like(delta0), atol=1e-6))

        # Non-zero (s, M_k) -> exact equivalence to merged linear weight
        with torch.no_grad():
            mod.weight.copy_(torch.randn_like(mod.weight) * 0.1)
            mod.mix.weight.copy_(torch.randn_like(mod.mix.weight) * 0.1)

        delta_mod = mod.forward_delta(x, V_r, U_sigma_r, late)
        # Merge: delta_W = U_r diag(sigma_r) (diag(s) + M_k^T) V_r^T (note row-vector convention x @ V_r @ M_k)
        s = mod.weight[0, 0]
        M_full = torch.diag(s)
        M_full[:k, :k] = M_full[:k, :k] + mod.mix.weight[0, 0]
        # Row-vector forward: x @ V_r @ M_full @ U_sigma_r = x @ (V_r @ M_full @ U_sigma_r)
        delta_W_T = V_r @ M_full @ U_sigma_r
        delta_merged = x @ delta_W_T
        self.assertTrue(torch.allclose(delta_mod, delta_merged, atol=1e-5, rtol=1e-5))

    def test_orthogonal_es_and_eb_pcgrad(self) -> None:
        torch.manual_seed(1)
        p1 = torch.nn.Parameter(torch.zeros(1, 1, 16), requires_grad=False)
        p2 = torch.nn.Parameter(torch.zeros(1, 1, 4, 4), requires_grad=False)
        space = ParameterSpace([("a.weight", p1), ("b.weight", p2)])
        dirs = sample_directions(space, seed=1234, step=1, n_dirs=8, device=torch.device("cpu"))

        self.assertEqual(dirs["a.weight"].shape, (8, 1, 1, 16))
        self.assertEqual(dirs["b.weight"].shape, (8, 1, 1, 4, 4))

        # Joint QR makes the full directions orthogonal across all active tensors.
        rows = torch.cat([dirs[name].flatten(1) for name, _ in space.active_params], dim=1)
        gram = rows @ rows.T / space.active_numel
        self.assertTrue(torch.allclose(gram, torch.eye(8), atol=1e-4))

        # Verify eb_ema + clip_pcgrad prevents negative CLIP dot product
        n_dirs, n_cols = 8, 16
        hps = torch.randn(2 * n_dirs, n_cols)
        pick = torch.randn(2 * n_dirs, n_cols)
        # Construct CLIP scores negatively correlated with HPS/Pick to trigger CLIP-PCGrad
        clip = -(hps + pick) + 0.05 * torch.randn(2 * n_dirs, n_cols)
        coeffs, diag = estimate_step_update(
            {"hpsv2": hps, "pickscore": pick, "clipscore": clip},
            sigma=0.08,
            eb_min_weight=0.35,
            hps_weight=1.0,
            pick_weight=1.3,
            clip_weight=1.25,
            clip_pcgrad=True,
        )
        self.assertEqual(len(coeffs), n_dirs)
        clip_grad = (clip[:n_dirs] - clip[n_dirs:]).mean(1).double()
        c_vec = torch.tensor(coeffs, dtype=torch.float64)
        self.assertGreaterEqual(float(torch.dot(c_vec, clip_grad).item()), -1e-9)
        self.assertGreaterEqual(diag["eb_w_hps"], 0.35 - 1e-9)

        # Verify proposal RMS computation
        prop = StepProposal(space, dirs, coeffs)
        self.assertTrue(math.isfinite(prop.normalized_rms))
        self.assertGreater(prop.normalized_rms, 0.0)

    def test_orthogonal_es_per_tensor_above_joint_qr_limit(self) -> None:
        # At 65,537 active coefficients, the sampler runs QR separately for each tensor.
        space = ParameterSpace([
            ("a.weight", torch.nn.Parameter(torch.zeros(32_768), requires_grad=False)),
            ("b.weight", torch.nn.Parameter(torch.zeros(32_769), requires_grad=False)),
        ])
        dirs = sample_directions(space, seed=1234, step=1, n_dirs=8, device=torch.device("cpu"))

        for name, param in space.active_params:
            with self.subTest(tensor=name):
                rows = dirs[name].flatten(1)
                gram = rows @ rows.T / param.numel()
                torch.testing.assert_close(gram, torch.eye(8), atol=1e-4, rtol=1e-5)

    def test_clean_tail_taper_schedule_4step(self) -> None:
        t_lo, t_hi = 0.15, 0.55
        model = torch.nn.Module()
        model.add_module("projection", torch.nn.Linear(4, 4))
        steering = SD3FewStepSteering(
            model, torch.device("cpu"), svf_rank=2, svf_targets=("projection",),
            clean_tail_taper=(t_lo, t_hi),
        )
        sigmas = torch.tensor(FOUR_STEP_SIGMAS)
        steering.select_bins(model, (), {"timestep": sigmas[:-1] * 1000})
        mids = (sigmas[:-1] + sigmas[1:]) / 2
        progress = ((mids - t_lo) / (t_hi - t_lo)).clamp(0, 1)
        torch.testing.assert_close(steering.tail_scale, (1 - torch.cos(torch.pi * progress)) / 2)

    def test_fewstep_cold_start_without_steering(self) -> None:
        encoder = Mock(device=torch.device("cpu"))
        encoder.encode.return_value = (torch.zeros(1, 1, 4), torch.zeros(1, 4))
        latent = torch.zeros(1, 3, 2, 2)
        transformer = Mock(return_value=(torch.full_like(latent, 0.5),))
        vae = Mock(dtype=torch.float32)
        vae.config.scaling_factor = 1.0
        vae.config.shift_factor = 0.0
        vae.decode.side_effect = lambda z, return_dict: (z,)

        def rollout(steering, cand_idx=None):
            return fewstep_rollout_to_01(
                transformer, vae, encoder, ["test"], latent,
                steering=steering, cand_idx=cand_idx,
            )

        cold = rollout(None)
        self.assertEqual(transformer.call_count, 4)
        torch.testing.assert_close(cold, torch.full_like(latent, 0.25))

        steering = Mock()
        idx = torch.tensor([0])
        with self.assertRaisesRegex(ValueError, "require FlowDice steering"):
            rollout(None, idx)
        torch.testing.assert_close(rollout(steering), cold)
        steering.reset_mock()
        torch.testing.assert_close(rollout(steering, idx), cold)
        self.assertEqual(steering.set_cand_idx.call_args_list, [call(idx), call(None)])

    def test_euler_step(self) -> None:
        latent = torch.ones(2, 4, 8, 8)
        velocity = torch.full_like(latent, 0.5)
        result = euler_step(latent, velocity, 1.0, 0.5)
        torch.testing.assert_close(result, latent - 0.5 * velocity)

    def test_step_schedule(self) -> None:
        args = Mock(
            max_steps=8, cosine_min_scale=0.5, sigma=1.0, update_rms=1.0,
            velocity_mean_budget=1.0, min_sigma=0.0, min_update_rms=0.6, min_drift_budget=0.0,
        )
        state = {}
        update_schedule(state, args, 4)
        self.assertAlmostEqual(state["sigma"], 0.75)
        update_schedule(state, args, 8)
        self.assertAlmostEqual(state["sigma"], 0.5)
        self.assertAlmostEqual(state["update_rms"], args.min_update_rms)
        self.assertAlmostEqual(state["velocity_mean_budget"], 0.5)
        self.assertAlmostEqual(state["velocity_max_budget"], 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
