# TGPO: Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks

![NeurIPS 2026](https://img.shields.io/badge/NeurIPS_2026-Accepted-success)
[![Conference](https://img.shields.io/badge/Arxiv-Paper-success?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2510.00225)


[<ins>Yue Meng</ins>](https://mengyuest.github.io/), [<ins>Fei Chen</ins>](https://scholar.google.com/citations?user=sq0N9XUAAAAJ&hl=en), [<ins>Chuchu Fan</ins>](https://chuchu.mit.edu/)

[<ins>Reliable Autonomous Systems Lab @ MIT (REALM)</ins>](https://aeroastro.mit.edu/realm/)

> An efficient model-free policy learning framework for complex STL specifications.


Official code release for the NeurIPS 2026 paper. TGPO decomposes STL tasks into timed subgoals and invariant constraints, then learns a time-conditioned policy with dense, stage-wise rewards. TGPO* adds critic-guided temporal search.

![Figure](figures/fig0_arch.png)
<p align="center"><em>Hierarchical RL framework based on STL decomposition.</em></p>

<table>
  <tr>
    <td style="width: 20%; text-align: center;"><img src="figures/env_0lin.png" width="95%"></td>
    <td style="width: 20%; text-align: center;"><img src="figures/env_1car.png" width="95%"></td>
    <td style="width: 20%; text-align: center;"><img src="figures/env_2arm.png" width="95%"></td>
    <td style="width: 20%; text-align: center;"><img src="figures/env_3drone.png" width="95%"></td>
    <td style="width: 20%; text-align: center;"><img src="figures/env_4ant.png" width="95%"></td>
  </tr>
  <tr>
    <td style="width: 20%; text-align: center;">Linear</td>
    <td style="width: 20%; text-align: center;">Unicycle</td>
    <td style="width: 20%; text-align: center;">Franka Panda</td>
    <td style="width: 20%; text-align: center;">Quadrotor</td>
    <td style="width: 20%; text-align: center;">Ant</td>
  </tr>
</table>


<p align="center"><em>TGPO solves for a wide range of task environments.</em></p>

![Figure](figures/fig1_bar.png)
<p align="center"><em>STL task success rates across environments.</em></p>

![Figure](figures/fig2_horizon.png)
<p align="center"><em>Performance across different task horizons.</em></p>

![Figure](figures/fig3_sim.png)
<p align="center"><em>Temporal assignments and resulting policy behaviors.</em></p>

## Installation
> Ubuntu 22.04 / 24.04 with GPU (Nvidia V100 / L40S / RTX4090); Python=3.10.16

Clone the release repository, then create the experiment environment. The commands below retain the environment recipe from the research code; transitive dependencies are not locked, and this release has not revalidated a fresh GPU installation.
```bash
git clone https://github.com/mengyuest/TGPO.git
cd TGPO

conda create -y -n mljax python=3.10.16
conda activate mljax
conda install -y pytorch==2.1.1 torchvision==0.16.1 pytorch-cuda=12.1 matplotlib imageio numpy==1.26.4 scipy==1.12.0 pandas -c pytorch -c nvidia
conda install -y libstdcxx-ng -c conda-forge
pip install "jax[cuda12]==0.4.26" gymnax distrax optax flax brax==0.12.3 mujoco==3.3.2 mujoco-mjx==3.3.2
pip install -e .
export LD_LIBRARY_PATH='' # Important! Set this before running the code.
```


Run commands from the repository root. `python -m tgpo.train_tgpo --help` lists all options and works without importing the training dependencies.

## Examples
### Linear
```bash
## (TGPO) Ours
python -m tgpo.train_tgpo -e 0lin_0ours_13 -E linear -M ours -i 13 -T 1000

## (TGPO*) Ours + Bayesian
python -m tgpo.train_tgpo -e 0lin_1oursB_13 -E linear -M ours -i 13 -T 1000 --oursB
```

### Unicycle
```bash
## (TGPO) Ours
python -m tgpo.train_tgpo -e 1car_0ours_13 -E unicycle -M ours -i 13 -T 1000

## (TGPO*) Ours + Bayesian
python -m tgpo.train_tgpo -e 1car_1oursB_13 -E unicycle -M ours -i 13 -T 1000 --oursB
```

### Franka Panda
```bash
## (TGPO) Ours
python -m tgpo.train_tgpo -e 2arm_0ours_13 -E panda -M ours -i 13 -T 2000

## (TGPO*) Ours + Bayesian
python -m tgpo.train_tgpo -e 2arm_1oursB_13 -E panda -M ours -i 13 -T 2000 --oursB
```

### Drone
```bash
## (TGPO) Ours
python -m tgpo.train_tgpo -e 3drone_0ours_13 -E drone -M ours -i 13 -T 4000

## (TGPO*) Ours + Bayesian
python -m tgpo.train_tgpo -e 3drone_1oursB_13 -E drone -M ours -i 13 -T 4000 --oursB

```

### Ant
Download the pretrained Ant tracking controller from [Google Drive](https://drive.google.com/drive/folders/1IQT1Y-mV_qjrkj7jVEDPbt1wUoSD8PUe?usp=sharing). Set `--track_nn_pretrained_path` to the absolute checkpoint directory containing the Flax checkpoint files (its path must contain `ckpt_`), or to an experiment directory containing `models/ckpt_last0`. Relative experiment paths are resolved under `../exps_tgpo/`. This external checkpoint is required for the default Ant hierarchy and is not included in this repository.
```bash
# Replace this with the downloaded checkpoint directory.
ANT_CHECKPOINT=/absolute/path/to/models/ckpt_last0
## (TGPO) Ours
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e 4ant_0ours_13 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --track_nn_pretrained_path "$ANT_CHECKPOINT"

## (TGPO*) Ours + Bayesian
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e 4ant_1oursB_13 -E ant -M ours -i 13 -T 2000 --nt 200 --n_chunks 50 --track_nn_pretrained_path "$ANT_CHECKPOINT" --oursB
```


## Running and evaluating experiments

`-E` selects the environment, `-M` the method, `-i` the STL task, `-e` the experiment name, and `-T` the number of training iterations. `--oursB` enables Bayesian temporal sampling, retention, and fusion. Implemented baseline paths include `tau-mdp`, `f-mdp`, `rnn`, `cem`, and `grad`; use the supplied scripts for their experiment settings. The parser retains the legacy `milp` choice, but its training path is not implemented.

The paper presets are applied after parsing: they set environment-specific action bounds and rewards, scale `tau-mdp` chunks, and reduce evaluation batch size for long horizons. `--not_default` bypasses those environment presets; `--no_max_critic` disables critic-based temporal selection. See `tgpo/config.py` for the complete configuration behavior.

Experiments write logs, `results.npz`, checkpoints in `models/`, and plots in `viz/` under `../exps_tgpo/`. `--save_data` also writes `traces.npz`. Set `MY_EXPS_DIR` to change the parent directory used by training. The paper plotting scripts currently expect the default `../exps_tgpo/` location.

To evaluate a saved policy with matching environment, method, task, and network options:

```bash
python -m tgpo.train_tgpo -E linear -M ours -i 13 --test \
  -P /absolute/path/to/experiment/models/ckpt_last0
```

Checkpoint paths follow the same convention as the Ant controller above. Evaluation requires the checkpoint from the corresponding training configuration.

## Reproduce paper results

These scripts launch thousands of runs. Start with an individual example above before launching a full sweep. Activate the experiment environment first. The shell scripts include their original memory settings; inspect them before running on your machine.

| Experiment | Training script | Analysis command |
| --- | --- | --- |
| Main comparison | `scripts/training_scripts_0_main_axis.sh` | `python -m tgpo.check_results_0_main` |
| Varied horizons | `scripts/training_scripts_1_horizon_bolt.sh` | `python -m tgpo.check_results_1_horizon` |
| Reward ablations | `scripts/training_scripts_2_ablation_core.sh` | `python -m tgpo.check_results_2_ablation` |
| State ablations | `scripts/training_scripts_3_abl_state_dart.sh` | `python -m tgpo.check_results_2_ablation` |

Main-comparison and horizon plots are saved under `../exps_tgpo/`; ablation summaries are printed to the terminal. The corresponding `scripts/generate_training_scripts_*.py` files generate the sweep commands.

## Code structure and release checks

- `tgpo/train_tgpo.py`: lightweight CLI and runtime setup before JAX imports.
- `tgpo/config.py`: argument parsing and paper experiment presets.
- `tgpo/networks.py`: feedforward and recurrent actor-critic networks.
- `tgpo/training.py`: environments, PPO updates, temporal search, evaluation, and plots.
- `tgpo/scene_spec.py`, `scene_params.py`, and `jax_stl_core_v1.py`: tasks and STL evaluation.
- `scripts/`: paper experiment sweeps and generators.

Run configuration and CLI regression checks with `python -m unittest discover -s tests -v`. These checks use the Python standard library; they do not validate GPU training or paper performance. The refactor preserves policy definitions, training equations, option names, and experiment presets. Run each training experiment in its own process because JAX closures capture the experiment configuration.

## Reference
```bibtex
@article{meng2025tgpo,
  title={TGPO: Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks},
  author={Meng, Yue and Chen, Fei and Fan, Chuchu},
  journal={arXiv preprint arXiv:2510.00225},
  year={2025}
}
```
