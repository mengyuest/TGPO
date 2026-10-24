"""Command-line options and paper experiment defaults (no JAX dependency)."""

import argparse


def build_parser():
    """Build the parser shared by the release CLI and configuration checks."""
    parser = argparse.ArgumentParser("Run timed waypoint RL for STL tasks")
    parser.add_argument("--seed", '-s', type=int, default=1007)
    parser.add_argument("--test_seed", type=int, default=1007_0711)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_envs", '-N', type=int, default=512)
    parser.add_argument("--total_timesteps", type=int, default=5e7)
    parser.add_argument("--total_iters", '-T', type=int, default=None)
    parser.add_argument("--nt", type=int, default=100)
    parser.add_argument("--dt", type=float, default=None)

    parser.add_argument("--stl_type", '-i', type=int, default=0)     # 5000
    parser.add_argument("--temperature", '-tau', type=float, default=100.0)
    parser.add_argument("--exp_name", '-e', type=str, default="llm_DEBUG")
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--cpu", action='store_true', default=False)
    parser.add_argument("--test", action='store_true', default=False)
    parser.add_argument("--train_print_freq", type=int, default=None)
    parser.add_argument("--print_freq", type=int, default=50)     # 50
    parser.add_argument("--viz_freq", type=int, default=4)     # 5000
    parser.add_argument("--save_freq", type=int, default=4)

    parser.add_argument("--suffix", type=str, default=None)
    parser.add_argument("--net_pretrained_path", '-P', type=str, default=None)
    parser.add_argument("--env", "-E", type=str, default="linear",
        choices=["linear", "unicycle", "drone", "panda", "ant"])
    parser.add_argument("--method", "-M", type=str, default="ours",
        choices=["ours", 'tau-mdp', "rnn", "cem", "grad", 'f-mdp', "milp"])

    parser.add_argument("--n_tvar", type=int, default=None)
    parser.add_argument("--t_buf", type=int, default=0)
    parser.add_argument("--bayesian", action='store_true', default=False)
    parser.add_argument("--test_bayesian", action='store_true', default=False)
    parser.add_argument("--u_max", type=float, default=4.0)
    parser.add_argument("--save_data", action='store_true', default=False)

    # hyper-params tuning (rewards)
    parser.add_argument("--u_penalty", type=float, default=-1.0)
    parser.add_argument("--inv_penalty", type=float, default=-4.0)
    parser.add_argument("--progress_reward", type=float, default=20.0)
    parser.add_argument("--success_reward", type=float, default=20.0)
    parser.add_argument("--stl_reward", type=float, default=1.0)
    parser.add_argument("--reward_dist", type=float, default=0.5)
    parser.add_argument("--safe_proceed", action='store_true', default=False)

    # TODO bayesian (MCMC/blend-ratio)
    parser.add_argument("--mcmc_prob", type=float, default=0.5)
    parser.add_argument("--num_warmup_steps", type=int, default=200)
    parser.add_argument("--num_samples", type=int, default=300)
    parser.add_argument("--value_scale", type=float, default=1.0)
    parser.add_argument("--mcmc_schedule", action='store_true', default=False)
    parser.add_argument("--mcmc_start", type=int, default=0)
    parser.add_argument("--start_prob", type=float, default=1.0)
    parser.add_argument("--end_prob", type=float, default=0.1)
    parser.add_argument("--lr_schedule", action='store_true', default=False)
    parser.add_argument("--mid_lr_schedule", action='store_true', default=False)
    parser.add_argument("--activation", type=str, default='relu', choices=["tanh", "relu"])

    parser.add_argument("--grid", action='store_true', default=False)
    parser.add_argument("--no_grid", action='store_true', default=False)
    parser.add_argument("--noise_scale", type=float, default=0.0)
    parser.add_argument("--n_chunks", type=int, default=20)
    parser.add_argument("--n_test_env", type=int, default=512)
    parser.add_argument("--n_test_tries", type=int, default=10)
    parser.add_argument("--reward_weight", type=float, default=1.0)
    parser.add_argument("--fmdp_beta", type=float, default=1.0)
    parser.add_argument("--lr_decay_factor", type=float, default=0.1)
    parser.add_argument("--hiddens", type=int, nargs="+", default=[512, 512, 512])
    parser.add_argument("--rnn_hidden_dim", type=int, default=512)

    parser.add_argument("--viz_only", action='store_true', default=False)

    parser.add_argument("--debug", action='store_true', default=False)
    parser.add_argument("--ent_coeff", type=float, default=0.01)
    parser.add_argument("--freq_viz", action='store_true', default=False)

    parser.add_argument("--max_v", type=float, default=8.0)
    parser.add_argument("--dth_scale", type=float, default=1.0)
    parser.add_argument("--dv_scale", type=float, default=6.0)

    # PPO setup
    parser.add_argument("--update_epochs", type=int, default=4)
    parser.add_argument("--num_minibatches", type=int, default=32)

    parser.add_argument("--x_clip", action='store_true', default=False)

    parser.add_argument("--cem_pop", type=int, default=512)
    parser.add_argument("--cem_elite", type=int, default=32)
    parser.add_argument("--cem_init_std", type=float, default=0.1)

    parser.add_argument("--max_critic", action='store_true', default=False)
    parser.add_argument("--n_max_critic", type=int, default=1000)
    parser.add_argument("--fixed_time", action='store_true', default=False)
    parser.add_argument("--hybrid_d", action='store_true', default=False)
    parser.add_argument("--progress_gap_penalty", type=float, default=1.0)
    parser.add_argument("--yaw_scalar", type=float, default=1.0)
    parser.add_argument("--drone_vmax", type=float, default=10.0)
    parser.add_argument("--drone_wmax", type=float, default=5.0)
    parser.add_argument("--progress_baseline", type=float, default=0.5) # 0-1.0
    parser.add_argument("--drone_type", type=str, choices=["full"], default="full")
    parser.add_argument("--zero_gravity", action='store_true', default=False)
    parser.add_argument("--agile", action='store_true', default=False)

    parser.add_argument("--XMAX", type=float, default=5.0)
    parser.add_argument("--YMAX", type=float, default=5.0)
    parser.add_argument("--ZMAX", type=float, default=5.0)

    parser.add_argument("--no_jit", action='store_true', default=False)

    parser.add_argument("--keep_top_tvars", '-KTT', action='store_true', default=False)
    parser.add_argument("--rank_tvars_by", type=str, choices=["score", "end_reward", "sum_reward", "critic"], default="score")
    parser.add_argument("--fuse_tvars", '-FT', action='store_true', default=False)
    parser.add_argument("--ablation_n_tvars", action='store_true', default=False)
    parser.add_argument("--n_top_tvars", type=int, default=int(0.2 * 512))
    # --ablation rewards
    parser.add_argument("--sparse_r", action='store_true', default=False)
    parser.add_argument("--sparse_r_inv", action='store_true', default=False)
    parser.add_argument("--sparse_r_inv_dist", action='store_true', default=False)
    parser.add_argument("--sparse_r_inv_prog", action='store_true', default=False)
    # --ablation state aug
    parser.add_argument("--state_x", action='store_true', default=False)
    parser.add_argument("--state_xt", action='store_true', default=False)
    parser.add_argument("--state_xtprog", action='store_true', default=False)
    parser.add_argument("--state_xtprogflag", action='store_true', default=False)

    parser.add_argument("--oursB", action='store_true', default=False)
    parser.add_argument("--not_default", action='store_true', default=False)
    parser.add_argument("--double_chunks", '-DC', action='store_true', default=False)

    # ant
    parser.add_argument("--ctrl_cost_weight", type=float, default=0.5)
    parser.add_argument("--healthy_reward", type=float, default=1.0)
    parser.add_argument("--reset_noise_scale", type=float, default=0.01)
    parser.add_argument("--goal_radius", type=float, default=10.0)
    parser.add_argument("--goal_radius_min", type=float, default=1.0)
    parser.add_argument("--track_nn_pretrained_path", type=str, default="g0918-035242_GOAL_ANT_norm_n4_4k")
    parser.add_argument("--low_hiddens", type=int, nargs="+", default=[512, 512, 512, 512])
    parser.add_argument("--forward_reward_scale", type=float, default=10.0)
    parser.add_argument("--action_gain", type=float, default=8.0)
    parser.add_argument("--dx_scale", type=float, default=1.0)
    parser.add_argument("--n_frames", type=int, default=4)
    parser.add_argument("--opt_timestep", type=float, default=0.0125)
    parser.add_argument("--hold_n", type=int, default=1)

    parser.add_argument("--solid", action='store_true', default=False)
    parser.add_argument("--gen_gif", action='store_true', default=False)
    parser.add_argument("--polar", action='store_true', default=False)
    parser.add_argument("--set_inv", action='store_true', default=False)
    parser.add_argument("--test_plot", action="store_true", default=False)
    parser.add_argument("--e2e_grad", action="store_true", default=False)

    parser.add_argument("--no_max_critic", action='store_true', default=False)
    parser.add_argument("--plot_corr", action='store_true', default=False)

    parser.add_argument("--dummy_res", action='store_true', default=False)

    return parser


def configure_args(args):
    """Apply the original paper presets to a parsed namespace, in place."""
    if args.test_plot:
        args.test = True

    if not args.not_default:
        if args.env == "linear":
            args.u_max = 4.0
            if args.dt is None:
                args.dt = 0.2
            args.inv_penalty = -4.0
            __ratio = 2.5
        elif args.env == "unicycle":
            args.u_max = 4.0
            if args.dt is None:
                args.dt = 0.2
            args.inv_penalty = -3.5
            __ratio = 2.5
        elif args.env == "panda":
            args.u_max = 2.0
            if args.dt is None:
                args.dt = 0.05
            args.inv_penalty = -4.0
            __ratio = 2.5
        elif args.env == "drone":
            args.u_max = 1.0
            if args.dt is None:
                args.dt = 0.10
            args.inv_penalty = -4.0
            __ratio = 10

        elif args.env == "ant":
            args.u_max = 1.0
            if args.dt is None:
                args.dt = 0.05
            if args.set_inv:
                print("INV=",args.inv_penalty)
            else:
                args.inv_penalty = -1.5
            __ratio = 10

        if args.env == "linear":
            if args.double_chunks:
                if args.nt > 500 and args.method=="tau-mdp":
                    __ratio *= 4
                else:
                    __ratio *= 2
        elif args.env == "unicycle":
            if args.double_chunks:
                if args.nt > 500 and args.method=="tau-mdp":
                    __ratio *= 20
                else:
                    __ratio *= 8
        else:
            if args.double_chunks:
                if args.nt > 500 and args.method=="tau-mdp":
                    __ratio *= 32
                else:
                    __ratio *= 32

        if args.nt>=1000:
            args.n_test_env = args.n_test_env // 4
        elif args.nt>=500:
            args.n_test_env = args.n_test_env // 2

        if args.method=="tau-mdp":
            args.n_chunks = int(args.n_chunks * __ratio)
            args.save_freq = int(args.save_freq * __ratio)
            args.viz_freq = int(args.viz_freq * __ratio)

        if args.env=="ant":
            args.n_max_critic = 50

    if args.test:
        args.n_chunks = -1
        assert args.net_pretrained_path is not None

    if args.oursB:
        args.bayesian = True
        args.keep_top_tvars = True
        args.fuse_tvars = True

    if args.total_iters is not None:
        if args.total_iters > 50000: # THIS MUST BE MISTAKE (might refer to args.total_timesteps)
            args.total_timesteps = args.total_iters
            print("!!!WARNING: total_iters=%d; set to total_timesteps automatically."%(args.total_iters))
        else:
            args.total_timesteps = args.total_iters * args.num_envs * args.nt

    if args.no_max_critic==False:
        args.max_critic = True
    args.freq_viz = True
    args.test_bayesian = True
    args.mid_lr_schedule = True
    args.x_clip=True

    if args.sparse_r:
        args.inv_penalty = 0.0
        args.progress_reward = 0.0
        args.success_reward = 0.0
        args.reward_dist = 0.0

    if args.sparse_r_inv:
        args.progress_reward = 0.0
        args.success_reward = 0.0
        args.reward_dist = 0.0

    if args.sparse_r_inv_dist:
        args.progress_reward = 0.0
        args.success_reward = 0.0

    if args.sparse_r_inv_prog:
        args.reward_dist = 0.0

    args.grid = True
    if args.no_grid:
        args.grid=False
    # TODO this wrapper needed to be changed
    if args.env == "linear":
        N_DIM = 2
        M_DIM = 2
        STL_N_OBS = 2
    elif args.env == "unicycle":
        N_DIM = 4
        M_DIM = 2
        STL_N_OBS = 2
    elif args.env == "panda":
        N_DIM = 7
        M_DIM = 7
        STL_N_OBS = 7
    elif args.env == "drone":
        N_DIM = 12
        M_DIM = 4
        STL_N_OBS = 3
    elif args.env == "ant":
        N_DIM = 29
        if args.e2e_grad:
            M_DIM = 8
        else:
            M_DIM = 2
        low_M_DIM = 8
        STL_N_OBS = 2
    else:
        raise NotImplementedError
    args.N_DIM = N_DIM
    args.M_DIM = M_DIM
    args.STL_N_OBS = STL_N_OBS

    return args


def parse_args(argv=None):
    """Parse arguments and apply experiment presets."""
    return configure_args(build_parser().parse_args(argv))
