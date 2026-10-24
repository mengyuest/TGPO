"""Regression checks for paper presets and the dependency-free entry point."""

import contextlib
import io
import subprocess
import sys
import unittest

from tgpo.config import parse_args


class ConfigurationTests(unittest.TestCase):
    def test_environment_dimensions_and_presets(self):
        for env, dims, dt, bound in [
            ('linear', (2, 2, 2), .2, 4.),
            ('unicycle', (4, 2, 2), .2, 4.),
            ('panda', (7, 7, 7), .05, 2.),
            ('drone', (12, 4, 3), .1, 1.),
            ('ant', (29, 2, 2), .05, 1.),
        ]:
            with self.subTest(env=env):
                args = parse_args(['-E', env, '-T', '10'])
                self.assertEqual((args.N_DIM, args.M_DIM, args.STL_N_OBS), dims)
                self.assertEqual(args.dt, dt)
                self.assertEqual(args.u_max, bound)
                self.assertEqual(args.total_timesteps, 10 * 512 * 100)

    def test_temporal_search_and_ablation_switches(self):
        args = parse_args(['--oursB', '--no_max_critic', '--no_grid', '--sparse_r'])
        self.assertTrue(args.bayesian and args.keep_top_tvars and args.fuse_tvars)
        self.assertFalse(args.max_critic or args.grid)
        self.assertEqual((args.inv_penalty, args.progress_reward,
                          args.success_reward, args.reward_dist), (0., 0., 0., 0.))

    def test_long_horizon_tau_mdp_scaling(self):
        args = parse_args(['-E', 'unicycle', '-M', 'tau-mdp', '--nt', '1000', '-DC'])
        self.assertEqual(args.n_test_env, 128)
        self.assertEqual(args.n_chunks, 1000)
        self.assertEqual(args.save_freq, 200)

    def test_custom_presets_and_ant_actions(self):
        args = parse_args(['--not_default', '--dt', '.03', '--u_max', '7'])
        self.assertEqual((args.dt, args.u_max), (.03, 7.))
        self.assertEqual(parse_args(['-E', 'ant', '--e2e_grad']).M_DIM, 8)

    def test_legacy_large_iteration_alias(self):
        with contextlib.redirect_stdout(io.StringIO()):
            args = parse_args(['-T', '50001'])
        self.assertEqual(args.total_timesteps, 50001)

    def test_evaluation_requires_checkpoint(self):
        with self.assertRaises(AssertionError):
            parse_args(['--test'])
        args = parse_args(['--test', '-P', '/tmp/models/ckpt_last0'])
        self.assertEqual(args.n_chunks, -1)

    def test_help_without_site_packages(self):
        result = subprocess.run(
            [sys.executable, '-S', '-m', 'tgpo.train_tgpo', '--help'],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--oursB', result.stdout)


if __name__ == '__main__':
    unittest.main()
