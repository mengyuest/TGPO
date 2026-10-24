"""Command-line entry point: python -m tgpo.train_tgpo --help."""

import os

from tgpo.config import parse_args


def main(argv=None):
    """Configure the runtime before importing JAX, then launch an experiment."""
    args = parse_args(argv)
    os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops"
    os.environ["JAX_DISABLE_MOST_FASTER_PATHS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    if args.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"

    from tgpo.training import run

    run(args)


if __name__ == "__main__":
    main()
