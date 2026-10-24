import os
os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops"
os.environ["JAX_DISABLE_MOST_FASTER_PATHS"] = "1"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
import logging
logging.getLogger('absl').setLevel(logging.ERROR)
import time
import argparse

import brax
from brax import base
from brax import math
from brax.envs.base import PipelineEnv, Env, State, Wrapper
from brax.io import mjcf
from etils import epath
import jax
import mujoco
from gymnax.environments import environment, spaces
######################################################
# TODO(yue)
import optax
import chex
import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.training.train_state import TrainState
from functools import partial
from typing import Sequence, NamedTuple, Optional, Tuple, Union, Any, List
from gymnax.environments.environment import Environment, EnvState, EnvParams
from flax.core import FrozenDict
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt

from dataclasses import replace

import tgpo.utils as utils
import tgpo.scene_utils as scene_utils
from flax.training import checkpoints

######## render #########
import io
from PIL import Image

from flax import struct, linen as nn
import distrax
from flax.linen.initializers import constant, orthogonal


@struct.dataclass
class AntParams(EnvParams):
    n_dim: int = 29
    m_dim: int = 8
    min_x: jnp.ndarray=jnp.array([-6.] * 2)
    max_x: jnp.ndarray=jnp.array([6.] * 2)
    min_action: float=jnp.array([-1.] * 8)
    max_action: float=jnp.array([1.] * 8)
    dt: float = 0.05  # time step
    nt: int = 100
    object_dict: FrozenDict = FrozenDict({
    # object_name: obj_id, type, x, y, z, dx, dy, dz 
    # type (0-circle, 1-square, 2-sphere, 3-cube)
    })
    object_list: chex.Array = None

@struct.dataclass
class GoalAntState(State):
    # This inherits from the standard Brax State and adds a goal field
    goal: jax.Array = None

class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray
    last_done: jnp.ndarray=jnp.zeros((1,))


@jax.jit
def compute_episodic_return(reward: jnp.ndarray, done: jnp.ndarray) -> jnp.ndarray:
    """
    reward: [T, N]
    done:   [T, N]   (0 or 1; cast to float inside)
    returns:
      ep_ret: [T, N] where
        ep_ret[t, n] = reward[t, n] + (1 - done[t-1, n]) * ep_ret[t-1, n]
    """
    # ensure floats
    reward = reward.astype(jnp.float32)
    done   = done.astype(jnp.float32)

    def scan_fn(carry: jnp.ndarray, inp: tuple[jnp.ndarray, jnp.ndarray]):
        prev_ret = carry           # shape (N,)
        r_t, d_t = inp             # each shape (N,)
        # if done==1, reset carry before adding
        new_ret = r_t + (1.0 - d_t) * prev_ret
        return new_ret, new_ret     # (next_carry, output)

    # init carry = zero returns at t = -1
    init = jnp.zeros(reward.shape[1], dtype=reward.dtype)

    # scan over time axis
    _, ep_returns = jax.lax.scan(
        scan_fn,
        init,                  # carry-in at t=0
        (reward, done),        # sequences of length T
        length=reward.shape[0]
    )
    return ep_returns  # [T, N]


class ActorCritic(nn.Module):
    action_dim: Sequence[int]
    hiddens: Sequence[int]
    activation: str
    is_discrete: bool
    
    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        actor_mean = x
        for hid in self.hiddens:
            actor_mean = nn.Dense(hid, kernel_init=orthogonal(np.sqrt(1)), bias_init=constant(0.0))(actor_mean)
            actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.1), bias_init=constant(0.0))(actor_mean)
        
        if self.is_discrete:
            pi = distrax.Categorical(logits=actor_mean)
        else:
            actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        critic = x
        for hid in self.hiddens:
            critic = nn.Dense(hid, kernel_init=orthogonal(np.sqrt(1)), bias_init=constant(0.0))(critic)
            critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(0.0), bias_init=constant(0.0))(critic)        
        critic = critic * 1.0
        return pi, jnp.squeeze(critic, axis=-1)


class Ant(PipelineEnv):
    def __init__(
        self,
        ctrl_cost_weight=0.5,
        use_contact_forces=False,
        contact_cost_weight=5e-4,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        healthy_z_range=(0.2, 1.0),
        contact_force_range=(-1.0, 1.0),
        reset_noise_scale=0.1,
        exclude_current_positions_from_observation=True,
        goal_radius=8.0,
        goal_radius_min=0.0,
        backend='generalized', extra_scene=None, # TODO(yue)
        **kwargs,
    ):
        current_dir = epath.Path(__file__).parent
        path = current_dir / 'custom_envs/xmls/ant_stl.xml'
        if extra_scene is not None:
            xml_str = scene_utils.handle_extra_scene(path, extra_scene)
            sys = mjcf.loads(xml_str)
        else:
            sys = mjcf.load(path)

        n_frames = 5

        if backend in ['spring', 'positional']:
            sys = sys.tree_replace({'opt.timestep': args.opt_timestep})
            n_frames = args.n_frames

        if backend == 'mjx':
            sys = sys.tree_replace({
                'opt.solver': mujoco.mjtSolver.mjSOL_NEWTON,
                'opt.disableflags': mujoco.mjtDisableBit.mjDSBL_EULERDAMP,
                'opt.iterations': 1,
                'opt.ls_iterations': 4,
            })

        if backend == 'positional':
            # TODO: does the same actuator strength work as in spring
            sys = sys.replace(
                actuator=sys.actuator.replace(
                    gear=200 * jnp.ones_like(sys.actuator.gear)
                )
            )

        kwargs['n_frames'] = kwargs.get('n_frames', n_frames)

        super().__init__(sys=sys, backend=backend, **kwargs)

        self._ctrl_cost_weight = ctrl_cost_weight
        self._use_contact_forces = use_contact_forces
        self._contact_cost_weight = contact_cost_weight
        self._healthy_reward = healthy_reward
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._contact_force_range = contact_force_range
        self._reset_noise_scale = reset_noise_scale
        self._exclude_current_positions_from_observation = (
            exclude_current_positions_from_observation
        )
        
        # TODO (Yue)
        self._goal_radius = goal_radius
        self._goal_radius_min = goal_radius_min

        if self._use_contact_forces:
            raise NotImplementedError('use_contact_forces not implemented.')
    
    
    def reset(self, rng: jax.Array) -> State:
        """Resets the environment to an initial state."""
        rng, rng1, rng2 = jax.random.split(rng, 3)

        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        q = self.sys.init_q + jax.random.uniform(
            rng1, (self.sys.q_size(),), minval=low, maxval=hi
        )
        qd = hi * jax.random.normal(rng2, (self.sys.qd_size(),))
        
        pipeline_state = self.pipeline_init(q, qd)
        obs = self._get_obs(pipeline_state)
        
        # TODO (Yue) Adding the goal
        rng3, rng4 = jax.random.split(rng2, 2)
        goal_r = jax.random.uniform(rng3, (), minval=self._goal_radius_min, maxval=self._goal_radius)
        goal_th = jax.random.uniform(rng4, (), minval=-jnp.pi, maxval=jnp.pi)
        goal_xy = jnp.array([goal_r * jnp.cos(goal_th), goal_r * jnp.sin(goal_th)])
        goal_xy = goal_xy + obs[:2]
        obs = jnp.concatenate([obs, goal_xy])

        reward, done, zero = jnp.zeros(3)
        metrics = {
            'reward_forward': zero,
            'reward_survive': zero,
            'reward_unhealthy': zero,
            'reward_ctrl': zero,
            'x_position': zero,
            'y_position': zero,
            'distance_from_origin': zero,
            'x_velocity': zero,
            'y_velocity': zero,
            'forward_reward': zero,
            'goal_dist': zero, # TODO(Yue)
            'my_debug_is_reached': zero,
            'my_debug_is_healthy': zero,
            'my_debug_goal_dist': zero,
        }
        return GoalAntState(pipeline_state, obs, reward, done, metrics, {}, goal_xy)
    
    
    def step(self, state: State, action: jax.Array) -> State:
        """Run one timestep of the environment's dynamics."""
        pipeline_state0 = state.pipeline_state
        assert pipeline_state0 is not None
        pipeline_state = self.pipeline_step(pipeline_state0, action)

        velocity = (pipeline_state.x.pos[0] - pipeline_state0.x.pos[0]) / self.dt
        forward_reward = velocity[0]

        min_z, max_z = self._healthy_z_range
        is_healthy = jnp.where(pipeline_state.x.pos[0, 2] < min_z, 0.0, 1.0)
        is_healthy = jnp.where(pipeline_state.x.pos[0, 2] > max_z, 0.0, is_healthy)
        if self._terminate_when_unhealthy:
            healthy_reward = self._healthy_reward
        else:
            healthy_reward = self._healthy_reward * is_healthy
        ctrl_cost = self._ctrl_cost_weight * jnp.sum(jnp.square(action))

        obs = self._get_obs(pipeline_state)
        obs = jnp.concatenate([obs, state.goal])
        
        if args.velocity_reward:
            tracking_dist = -1.0
            reached_goal = jnp.linalg.norm(obs[:2]) * 0 > 1.0
            reward = forward_reward + healthy_reward - ctrl_cost
        else:
            tracking_dist = jnp.linalg.norm(obs[:2]-state.goal)
            tracking_reward1 = -tracking_dist * args.dist_reward
            
            goal_vector = state.goal - obs[:2]
            velocity_vector = jnp.array([velocity[0], velocity[1]])
            reward_forward = jnp.dot(velocity_vector, goal_vector)/jnp.clip(jnp.linalg.norm(goal_vector), 1e-4, 1e4)
            tracking_reward2 = args.forward_reward_scale * reward_forward
            
            reached_goal = tracking_dist < 0.3
            reward = tracking_reward2 + healthy_reward - ctrl_cost
        if args.velocity_reward:
            done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0
        else:
            done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0
            done = jnp.where(reached_goal, 1.0, done)
             
        state.metrics.update(
            reward_forward=forward_reward,
            reward_survive=healthy_reward,
            reward_ctrl=-ctrl_cost,
            reward_unhealthy=1.0-is_healthy,
            x_position=pipeline_state.x.pos[0, 0],
            y_position=pipeline_state.x.pos[0, 1],
            distance_from_origin=math.safe_norm(pipeline_state.x.pos[0]),
            x_velocity=velocity[0],
            y_velocity=velocity[1],
            forward_reward=forward_reward,
            goal_dist=tracking_dist,
            my_debug_is_reached=jnp.where(reached_goal, 1.0, 0.0),
            my_debug_is_healthy=is_healthy,
            my_debug_goal_dist=tracking_dist,
        )
        return state.replace(
            pipeline_state=pipeline_state, obs=obs, reward=reward, done=done#, info=info
        )
    
    def _get_obs(self, pipeline_state: base.State) -> jax.Array:
        """Observe ant body position and velocities."""
        qpos = pipeline_state.q
        qvel = pipeline_state.qd

        if self._exclude_current_positions_from_observation:
            qpos = pipeline_state.q[2:]

        return jnp.concatenate([qpos] + [qvel])


class GymnaxWrapper(object):
    """Base class for Gymnax wrappers."""
    def __init__(self, env):
        self._env = env

    # provide proxy access to regular attributes of wrapped object
    def __getattr__(self, name):
        return getattr(self._env, name)

@struct.dataclass
class LogEnvState:
    env_state: environment.EnvState
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int
    timestep: int

class LogWrapper(GymnaxWrapper):
    """Log the episode returns and lengths."""

    def __init__(self, env: environment.Environment):
        super().__init__(env)

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey, params: Optional[environment.EnvParams] = None
    ) -> Tuple[chex.Array, environment.EnvState]:
        obs, env_state = self._env.reset(key, params)
        state = LogEnvState(env_state, 0, 0, 0, 0, 0)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: environment.EnvState,
        action: Union[int, float],
        params: Optional[environment.EnvParams] = None,
    ) -> Tuple[chex.Array, environment.EnvState, float, bool, dict]:
        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action, params
        )
        new_episode_return = state.episode_returns + reward
        new_episode_length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            episode_lengths=new_episode_length * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done)
            + new_episode_return * done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - done)
            + new_episode_length * done,
            timestep=state.timestep + 1,
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["timestep"] = state.timestep
        info["returned_episode"] = done
        return obs, state, reward, done, info

class ClipAction(GymnaxWrapper):
    def __init__(self, env, low=-1.0, high=1.0):
        super().__init__(env)
        self.low = low
        self.high = high

    def step(self, key, state, action, params=None):
        """TODO: In theory the below line should be the way to do this."""
        action = jnp.clip(action, self.low, self.high)
        return self._env.step(key, state, action, params)


class GoalAutoResetWrapper(Wrapper):
  """Automatically resets Brax envs that are done."""

  def reset(self, rng: jax.Array) -> State:
    state = self.env.reset(rng)
    state.info['first_pipeline_state'] = state.pipeline_state
    state.info['first_obs'] = state.obs
    state.info['first_goal'] = state.goal
    return state

  def step(self, state: State, action: jax.Array) -> State:
    if 'steps' in state.info:
      steps = state.info['steps']
      steps = jnp.where(state.done, jnp.zeros_like(steps), steps)
      state.info.update(steps=steps)
    state = state.replace(done=jnp.zeros_like(state.done))
    state = self.env.step(state, action)

    def where_done(x, y):
      done = state.done
      if done.shape and done.shape[0] != x.shape[0]:
        return y
      if done.shape:
        done = jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1))  # type: ignore
      return jnp.where(done, x, y)

    pipeline_state = jax.tree.map(
        where_done, state.info['first_pipeline_state'], state.pipeline_state
    )
    obs = jax.tree.map(where_done, state.info['first_obs'], state.obs)
    goal = jax.tree.map(where_done, state.info['first_goal'], state.goal)
    return state.replace(pipeline_state=pipeline_state, obs=obs, goal=goal)

class MyEpisodeWrapper(Wrapper):
  """Maintains episode step count and sets done at episode end."""

  def __init__(self, env: Env, episode_length: int, action_repeat: int):
    super().__init__(env)
    self.episode_length = episode_length
    self.action_repeat = action_repeat

  def reset(self, rng: jax.Array) -> State:
    state = self.env.reset(rng)
    state.info['steps'] = jnp.zeros(rng.shape[:-1])
    state.info['truncation'] = jnp.zeros(rng.shape[:-1])
    # Keep separate record of episode done as state.info['done'] can be erased
    # by AutoResetWrapper
    state.info['episode_done'] = jnp.zeros(rng.shape[:-1])
    episode_metrics = dict()
    episode_metrics['sum_reward'] = jnp.zeros(rng.shape[:-1])
    episode_metrics['length'] = jnp.zeros(rng.shape[:-1])
    for metric_name in state.metrics.keys():
      episode_metrics[metric_name] = jnp.zeros(rng.shape[:-1])
    state.info['episode_metrics'] = episode_metrics
    return state

  def step(self, state: State, action: jax.Array) -> State:
    def f(state, _):
      nstate = self.env.step(state, action)
      return nstate, nstate.reward

    state, rewards = jax.lax.scan(f, state, (), self.action_repeat)
    state = state.replace(reward=jnp.sum(rewards, axis=0))
    steps = state.info['steps'] + self.action_repeat
    one = jnp.ones_like(state.done)
    zero = jnp.zeros_like(state.done)
    episode_length = jnp.array(self.episode_length, dtype=jnp.int32)
    done = jnp.where(steps >= episode_length, one, state.done)
    state.info['truncation'] = jnp.where(
        steps >= episode_length, 1 - state.done, zero
    )
    state.info['steps'] = steps

    # Aggregate state metrics into episode metrics
    prev_done = state.info['episode_done']
    state.info['episode_metrics']['sum_reward'] += jnp.sum(rewards, axis=0)
    state.info['episode_metrics']['sum_reward'] *= (1 - prev_done)
    state.info['episode_metrics']['length'] += self.action_repeat
    state.info['episode_metrics']['length'] *= (1 - prev_done)
    for metric_name in state.metrics.keys():
      if "my_debug" in metric_name:
          state.info['episode_metrics'][metric_name] = state.metrics[metric_name]
      elif metric_name != 'reward':
        state.info['episode_metrics'][metric_name] += state.metrics[metric_name]
        state.info['episode_metrics'][metric_name] *= (1 - prev_done)
    state.info['episode_done'] = done
    return state.replace(done=done)

class MyBraxGymnaxWrapper:
    def __init__(self, env, episode_length=1000, action_repeat=1):
        env = MyEpisodeWrapper(env, episode_length=episode_length, action_repeat=action_repeat)
        env = GoalAutoResetWrapper(env)
        self._env = env
        self.action_size = env.action_size
        self.observation_size = (env.observation_size,)
        self.sys = self._env.sys
        self.dt = self._env.dt

    def reset(self, key, params=None):
        state = self._env.reset(key)
        return state.obs, state

    def step(self, key, state, action, params=None):
        next_state = self._env.step(state, action)
        return next_state.obs, next_state, next_state.reward, next_state.done > 0.5, next_state.info #{}

    def observation_space(self, params):
        return spaces.Box(
            low=-jnp.inf,
            high=jnp.inf,
            shape=(self._env.observation_size,),
        )

    def action_space(self, params):
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._env.action_size,),
        )

def make_env_step_pure(env, env_params, local_n_envs, normalize_wrapper):    
    def _env_step_mlp(runner_state, unused):
        train_state, env_state, last_obs, rng = runner_state

        # SELECT ACTION
        rng, _rng = jax.random.split(rng)
        pi, value = train_state.apply_fn(train_state.params, normalize_wrapper(last_obs))
        action = pi.sample(seed=_rng)
        log_prob = pi.log_prob(action)

        # STEP ENV
        rng, _rng = jax.random.split(rng)
        rng_step = jax.random.split(_rng, local_n_envs)
        obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0,0,0,None))(
            rng_step, env_state, action, env_params
        )

        transition = Transition(
            done, action, value, reward, log_prob, last_obs, info, done
        )
        runner_state = (train_state, env_state, obsv, rng)
        return runner_state, transition

    return _env_step_mlp

def make_ppo(env, env_params, config, normalize_wrapper):
    def train_step_fn(carry, num_updates_per_chunk):
        train_state, env_state, last_obs, rng = carry
        start_step_idx = train_state.step // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])
        def _update_step(runner_state_aug, unused):
            for_idx, runner_state = runner_state_aug
            # INIT SETUP
            train_state, _, _, old_rng = runner_state
            rng, rng2 = jax.random.split(old_rng, 2)
            reset_obsv, env_state = reset_env_obs_state(env, env_params, rng2, config["NUM_ENVS"])
            runner_state = (train_state, env_state, reset_obsv, rng)
            
            # COLLECT TRAJECTORIES
            runner_state, traj_batch = jax.lax.scan(
                make_env_step_pure(env, env_params, config["NUM_ENVS"], normalize_wrapper), runner_state, None, config["NUM_STEPS"]
            )
           
            new_info = traj_batch.info
            new_info["returned_episode_returns"] = compute_episodic_return(reward=traj_batch.reward, done=traj_batch.done)
            traj_batch = traj_batch._replace(info=new_info)
            
            train_state, env_state, last_obs, rng = runner_state
            _, last_val = train_state.apply_fn(train_state.params, normalize_wrapper(last_obs))
            
            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = transition.done, transition.value, transition.reward
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    return (gae, value), gae
                _, advantages = jax.lax.scan( _get_advantages, (jnp.zeros_like(last_val), last_val), traj_batch, reverse=True, unroll=16)
                return advantages, advantages + traj_batch.value
            advantages, targets = _calculate_gae(traj_batch, last_val)
            
            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minibatch(train_state, batch_info):
                    traj_batch, advantages, targets = batch_info
                    
                    def _loss_fn(params, traj_batch, gae, targets):
                        # RERUN NETWORK
                        pi, value = train_state.apply_fn(params, normalize_wrapper(traj_batch.obs))
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

                        # CALCULATE ACTOR LOSS
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * gae)
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        total_loss = loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
                        return total_loss, (value_loss, loss_actor, entropy)


                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, traj_batch, advantages, targets
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                
                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert (
                    batch_size == config["NUM_STEPS"] * config["NUM_ENVS"]
                ), "batch size must be equal to number of steps * number of envs"
                
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree_util.tree_map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )
                shuffled_batch = jax.tree_util.tree_map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )
                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.reshape(
                        x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
                    ),
                    shuffled_batch,
                )
            
                train_state, total_loss = jax.lax.scan(
                    _update_minibatch, train_state, minibatches
                )
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, total_loss
            
            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            metric = traj_batch.info
            rng = update_state[-1]
            
            if args.debug or args.freq_viz:
                metric["state"] = traj_batch.obs
                metric["action"] = traj_batch.action
                metric["reward"] = traj_batch.reward
            def _print():
                jax.debug.print("PPO Training [{}/{}] reward:{}  unhealthy:{}  survive:{}  dist:{}  vx:{}  vy:{}", 
                                for_idx, int(config["NUM_UPDATES"]), jnp.mean(traj_batch.reward),
                                jnp.mean(metric["episode_metrics"]["reward_unhealthy"]),
                                jnp.mean(metric["episode_metrics"]["reward_survive"])/args.healthy_reward,
                                jnp.mean(metric["episode_metrics"]["goal_dist"]),
                                jnp.mean(metric["episode_metrics"]["x_velocity"]), 
                                jnp.mean(metric["episode_metrics"]["y_velocity"]),
                                )
                return 0
            jax.lax.cond(for_idx % int(max(1, (config["NUM_UPDATES"]//10))) == 0, _print, lambda: 0)
            
            runner_state = (train_state, env_state, last_obs, rng)
            for_idx+=1
            return (for_idx, runner_state), metric
        
        runner_state_aug = (start_step_idx, (train_state, env_state, last_obs, rng))
        (_, final_runner_state), metric = jax.lax.scan(
            _update_step, runner_state_aug, None, num_updates_per_chunk)
            
        return final_runner_state, metric
    
    return train_step_fn


def stack_or_concatenate(*arrays):
    """Stacks 0-D arrays and concatenates arrays with 1 or more dimensions."""
    first_item = arrays[0]
    if isinstance(first_item, str):
        return list(arrays)
    elif arrays[0].ndim == 0:
        # It's a scalar, so stack them to create a 1D array
        # e.g., (5.0, 4.2, 1.1) -> [5.0, 4.2, 1.1]
        return jnp.stack(arrays)
    else:
        # It has dimensions, so concatenate along the first axis as before
        return jnp.concatenate(arrays, axis=0)

def get_optimizer(config):
    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac
    
    def ad_linear_schedule2(count):
        progress = (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        # progress 0->1
        lr_init = config["LR"]
        lr_end = config["LR"] * args.lr_decay_factor
        lr_start_decay = 0.0
        alpha = (jnp.clip(progress, lr_start_decay, 1.0) - lr_start_decay) / (1 - lr_start_decay)
        scheduled_lr = lr_init * (1-alpha) + lr_end * alpha
        return scheduled_lr
    
    if args.lr_schedule:
        tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
    elif args.mid_lr_schedule:
        tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=ad_linear_schedule2),
            )
    else:
        tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=config["LR"], eps=1e-5),
            )
    return tx


def reset_env_obs_state(env, env_params, rng, n_envs):
    reset_rng = jax.random.split(rng, n_envs)
    obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(reset_rng, env_params)
    return obsv, env_state


def goal_visualize(trajs:jnp.ndarray, first_done:jnp.ndarray, env_params: any, img_path:str, sparse_points=None, n_rows=2, n_cols=2, cache_plot=None):
    # trajs in shape (T, N, k)
    # first_done (N)
    N_TRAJS = 5
    REGION_LW = 1.0
    REGION_ALPHA = 0.6
    SCATTER_SIZE = 24
    MARKERSIZE = 1
    TRAJ_LW = 1.0
    TRAJ_ALPHA = 0.6
    
    plt.figure(figsize=(6, 6))
    ax = plt.gca()
    color_list = ["blue", "green", "grey", "orange", "royalblue", "purple", "brown", "salmon", "pink", "lightblue"]
    color_idx = 0
    if trajs is not None:
        for ni in range(N_TRAJS):
            if first_done is None:
                t_max = trajs.shape[0]
                for t_max_i in range(1, t_max):
                    if trajs[0,ni,29]!=trajs[t_max_i,ni,29] or trajs[0,ni,30]!=trajs[t_max_i,ni,30]:
                        t_max_i-=1
                        break
                t_max = t_max_i
            else:
                t_max = first_done[ni]
            plt.scatter(trajs[0][ni,0], trajs[0][ni,1], color="orange", s=SCATTER_SIZE, zorder=9999)
            plt.plot(trajs[:t_max,ni,0], trajs[:t_max,ni,1], color=color_list[ni%len(color_list)], marker='o', markersize=MARKERSIZE, linewidth=TRAJ_LW, alpha=TRAJ_ALPHA)
            plt.scatter(trajs[0,ni,29], trajs[0,ni,30], color=color_list[ni%len(color_list)], s=SCATTER_SIZE*3, alpha=0.5, zorder=9999)
            
    plt.axis("scaled")
    buffer = 0.5
    plt.xlim(env_params.min_x[0]-buffer, env_params.max_x[0]+buffer)
    plt.ylim(env_params.min_x[1]-buffer, env_params.max_x[1]+buffer)
    plt.savefig(img_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()


def test_ant(env, env_params, train_state, rng, normalize_wrapper, chunk_i):
    # GoalAntState(pipeline_state, obs, reward, done, metrics, {}, goal_xy)
    N_TEST_ENV = 512
    N_VIZ = 10
    
    _rng, _rng1, _rng2 = jax.random.split(rng, 3)
    obsv, env_state = reset_env_obs_state(env, env_params, _rng, N_TEST_ENV)
    
    ring_r0 = args.goal_radius * 0.05 + args.goal_radius_min * 0.95
    ring_r1 = args.goal_radius * 0.95 + args.goal_radius_min * 0.05
    
    goal_r = jax.random.uniform(_rng1, (N_TEST_ENV,), minval=ring_r0, maxval=ring_r1)
    goal_th = jax.random.uniform(_rng2, (N_TEST_ENV,), minval=-jnp.pi, maxval=jnp.pi)
    goal_r = goal_r.at[:N_VIZ].set(args.goal_radius * 0.8 + args.goal_radius_min * 0.2)
    goal_th = goal_th.at[:N_VIZ].set(jnp.linspace(-jnp.pi, jnp.pi, N_VIZ, endpoint=False))
    goal_xy = jnp.stack([goal_r * jnp.cos(goal_th), goal_r * jnp.sin(goal_th)], axis=-1)
    goal_xy = goal_xy + obsv[:, :2]
    
    obsv = obsv.at[:,-2:].set(goal_xy)
    env_state = replace(env_state, obs=obsv)
    env_state = replace(env_state, goal=goal_xy)
    
    runner_state = (train_state, env_state, obsv, _rng)
    runner_state, traj_batch = jax.lax.scan(
        make_env_step_pure(env, env_params, N_TEST_ENV, normalize_wrapper), 
            runner_state, None, env_params.nt)

    
    dense_trajs = traj_batch.obs[:, :, :]
    info = traj_batch.info
    done = traj_batch.done
    
    n_healthy = 0
    n_success = 0
    avg_tracked_dist=[]
    avg_traj_len=[]
    for traj_i in range(N_TEST_ENV):
        n_healthy+=1
        sum_tracked_dist = 0
        for ti in range(args.nt):
            n_len = ti+1
            sum_tracked_dist += info["episode_metrics"]["my_debug_goal_dist"] 
            if info["episode_metrics"]["my_debug_is_reached"][ti, traj_i]==1.0:
                n_success+=1
                break
            if ti>0 and info["episode_metrics"]["my_debug_is_healthy"][ti, traj_i]==0:
                n_healthy-=1
                break
        
        sum_tracked_dist = sum_tracked_dist / (ti+1)
        avg_tracked_dist.append(sum_tracked_dist)
        avg_traj_len.append(n_len)
    avg_tracked_dist = np.mean(avg_tracked_dist)
    avg_traj_len = np.mean(avg_traj_len)
    print("Chunk-%03d healthy:%.4f  success:%.4f  dist:%.4f trajlen:%.2f"%(chunk_i, n_healthy/N_TEST_ENV, n_success/N_TEST_ENV, avg_tracked_dist, avg_traj_len))

    N_TRAJS = N_VIZ
    SCATTER_SIZE = 24
    MARKERSIZE = 1
    TRAJ_LW = 1.0
    TRAJ_ALPHA = 0.6
    
    plt.figure(figsize=(6, 6))
    ax = plt.gca()
    color_list = ["blue", "green", "grey", "orange", "royalblue", "purple", "brown", "salmon", "pink", "lightblue"]
    color_idx = 0
    
    trajs = dense_trajs
    first_done = None
    
    if trajs is not None:
        for ni in range(N_TRAJS):
            if first_done is None:
                t_max = trajs.shape[0]
                for t_max_i in range(1, t_max):
                    if trajs[0,ni,29]!=trajs[t_max_i,ni,29] or trajs[0,ni,30]!=trajs[t_max_i,ni,30]:
                        t_max_i-=1
                        break
                t_max = t_max_i
                # print(ni, t_max)
            else:
                t_max = first_done[ni]
            plt.scatter(trajs[0][ni,0], trajs[0][ni,1], color="orange", s=SCATTER_SIZE, zorder=9999)
            plt.plot(trajs[:t_max,ni,0], trajs[:t_max,ni,1], color=color_list[ni%len(color_list)], marker='o', markersize=MARKERSIZE, linewidth=TRAJ_LW, alpha=TRAJ_ALPHA)
            plt.scatter(trajs[0,ni,29], trajs[0,ni,30], color=color_list[ni%len(color_list)], s=SCATTER_SIZE*3, alpha=0.5, zorder=9999)
            
    plt.axis("scaled")
    buffer = 0.5
    plt.xlim(env_params.min_x[0]-buffer, env_params.max_x[0]+buffer)
    plt.ylim(env_params.min_x[1]-buffer, env_params.max_x[1]+buffer)
    plt.savefig("%s/sim_test_chunk%04d.png"%(args.viz_dir, chunk_i), bbox_inches='tight', pad_inches=0.1)
    plt.close()
    
    return


def main():
    utils.setup_exp_and_logger(args, test=args.test)
    
    env_params = AntParams(
        n_dim = N_DIM,
        m_dim = M_DIM,
        min_x = jnp.array([-16.0, -16.0]),
        max_x = jnp.array([16.0, 16.0]),
        min_action = -1.0,
        max_action = 1.0,
        dt=args.dt,
        nt=args.nt,
    )
    
    NT = env_params.nt
    X = int(env_params.nt//100)

    if args.normalized:
        env_params = replace(env_params, object_dict=FrozenDict({
            # object_name: obj_id, type, x, y, z, dx, dy, dz  (0-circle, 1-square, 2-sphere, 3-cube)
            "x": jnp.array([0, 1, -0.0, -0.0, 0.0, 1.0, 1.0, 0.0]),
            "A": jnp.array([1, 0, 3.0, 3.0, 0.0, 0.6, 0.6, 0.0]),
            "B": jnp.array([2, 0, 0.0, 0.0, 0.0, 1.5, 1.5, 0.0]),
        }))
    else:
        env_params = replace(env_params, object_dict=FrozenDict({
            # object_name: obj_id, type, x, y, z, dx, dy, dz  (0-circle, 1-square, 2-sphere, 3-cube)
            "x": jnp.array([0, 1, -3.0, -3.0, 0.0, 1.0, 1.0, 0.0]),
            "A": jnp.array([1, 0, 3.0, 3.0, 0.0, 0.6, 0.6, 0.0]),
            "B": jnp.array([2, 0, 0.0, 0.0, 0.0, 1.5, 1.5, 0.0]),
        }))
    env_params = replace(env_params, object_list=scene_utils.convert_object_list(env_params.object_dict))
    
    config = {
        "LR": args.lr,
        "NUM_ENVS": args.num_envs,
        "NUM_STEPS": env_params.nt,
        "TOTAL_TIMESTEPS": args.total_timesteps, # 2e5 # 2e8
        "UPDATE_EPOCHS": 4,
        "NUM_MINIBATCHES": 32,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "CLIP_EPS": 0.2,
        "ENT_COEF": 0.01,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": args.activation,
        "NORMALIZE_ENV": True,
        "T_MAX": env_params.nt,
        "N_CHUNKS": args.n_chunks,
        "RNN_HIDDEN_DIM": 512,
        "CEM_POP": 100,
        "CEM_ELITE": 32,
        "CEM_INIT_STD": 0.1,
    }
    
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    config["MINIBATCH_SIZE"] = config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    config["NUM_UPDATES_PER_CHUNK"] = config["NUM_UPDATES"] // args.n_chunks
    
    # SEED 
    rng = jax.random.PRNGKey(args.seed)
    rng, _rng = jax.random.split(rng)
    
    rng_test = jax.random.PRNGKey(args.seed+1)
    
    # CREATE ENV
    env = Ant(backend='positional', exclude_current_positions_from_observation=False, extra_scene=env_params, terminate_when_unhealthy=True, 
              healthy_reward=args.healthy_reward, ctrl_cost_weight=args.ctrl_cost_weight)
    env = ClipAction(MyBraxGymnaxWrapper(env, episode_length=args.nt, action_repeat=1))
    visualize_func = goal_visualize
    
    
    # TODO(Yue)
    if args.normalized:
        def normalize_wrapper(x):
            return jnp.concatenate([
                x[..., 2:29],
                x[..., 29:31] - x[..., 0:2] 
            ], axis=-1)
    else:
        def normalize_wrapper(x):
            return jnp.concatenate([
                x[..., 0:29],
                x[..., 29:31] - x[..., 0:2] 
            ], axis=-1)
    
    # CREATE NETWORK
    network = ActorCritic(M_DIM, hiddens=args.hiddens, activation=config["ACTIVATION"], is_discrete=False)
    init_x = jnp.zeros(N_DIM)
    network_params = network.init(_rng, normalize_wrapper(init_x))
    tx = get_optimizer(config)
    train_state = TrainState.create(
        apply_fn=network.apply,
        params=network_params,
        tx=tx,
    )

    if args.test:
        if args.net_pretrained_path is not None:
            train_state = checkpoints.restore_checkpoint(
                ckpt_dir=utils.jax_smart_path(args.net_pretrained_path),
                target=train_state,
            )
        
        test_ant(env, env_params, train_state, rng, normalize_wrapper, 0)
        return
    
    # INIT/RESET
    rng, _rng = jax.random.split(rng)
    obsv, env_state = reset_env_obs_state(env, env_params, _rng, config["NUM_ENVS"])

    # COMPILE PPO CODE
    carry = [train_state, env_state, obsv, rng]
    train_jit = jax.jit(make_ppo(env, env_params, config, normalize_wrapper), static_argnames=["num_updates_per_chunk"])
    
    # MAIN TRAIN LOOP
    all_metrics = []
    test_ant(env, env_params, carry[0], rng_test, normalize_wrapper, 0)
    
    for chunk_i in range(args.n_chunks):
        carry, metrics_chunk = train_jit(carry, config["NUM_UPDATES_PER_CHUNK"])
        
        all_metrics.append(metrics_chunk)
        all_metrics[-1]["returned_episode_returns"] = jnp.mean(all_metrics[-1]["returned_episode_returns"], axis=-1)
        
        if chunk_i % args.save_freq ==0 or chunk_i == args.n_chunks - 1:
            checkpoints.save_checkpoint(
                        ckpt_dir=os.path.abspath(args.model_dir),  # The directory to save in
                        target=carry[0],          # The object to save (your train_state)
                        step=0,                   # The current training step or epoch
                        prefix='ckpt_last',       # A prefix for the checkpoint file name
                        keep=1,                   # How many models to keep
                        overwrite=True,           # Overwrites the last saved checkpoint of the same step
                    )
        
        if args.debug or args.freq_viz:
            # Test case
            test_ant(env, env_params, carry[0], rng_test, normalize_wrapper, chunk_i+1)
            
            if chunk_i % args.viz_freq ==0 or chunk_i == args.n_chunks - 1:
                viz_train_trajs = metrics_chunk['state']
                visualize_func(viz_train_trajs[0, :], None, env_params, "%s/viz_%03d_dense.png"%(args.viz_dir, chunk_i), n_rows=5, n_cols=5)
            
            del all_metrics[-1]["state"]
            del all_metrics[-1]["action"]
            del all_metrics[-1]["reward"]
            del all_metrics[-1]["episode_done"]
            del all_metrics[-1]["first_obs"]
            del all_metrics[-1]["first_pipeline_state"]
            del all_metrics[-1]["steps"]
            del all_metrics[-1]["episode_metrics"]
            del all_metrics[-1]["truncation"]
        
    metrics = jax.tree_util.tree_map(stack_or_concatenate, *all_metrics)
    train_state, _, _, _rng = carry
    ttt3=time.time()
    
    # TEST & VISUALIZATION
    out_array = metrics["returned_episode_returns"]
    scene_utils.plot_curve(out_array.reshape(-1), "Updates", "Return", "%s/rl_dense_return_iter.png"%(args.viz_dir))
    scene_utils.plot_curve(out_array[:,0], "Updates", "Return (episode)", "%s/rl_episodic_return0_iter.png"%(args.viz_dir))
    scene_utils.plot_curve(out_array[:,-1], "Updates", "Return (episode)", "%s/rl_episodic_return1_iter.png"%(args.viz_dir))

    obsv, env_state = reset_env_obs_state(env, env_params, _rng, args.n_test_env)
    runner_state = (train_state, env_state, obsv, _rng)
    runner_state, traj_batch = jax.lax.scan(
        make_env_step_pure(env, env_params, args.n_test_env, normalize_wrapper), runner_state, None, env_params.nt)

    dense_trajs = traj_batch.obs[:, :, :]
    infos = traj_batch.info
    dbg_idx = 0
    print("#"*32)
    print(infos.keys())
    for key in infos:
        if hasattr(infos[key], "shape"):
            print(key, infos[key].shape)
    print("#"*32)
    for row_i in range(dense_trajs.shape[0]):    
        S_curr = dense_trajs[row_i,dbg_idx,:]
        print("t:%03d state:%s"%(row_i, ", ".join(["%.2f"%xx for xx in S_curr])))
    
    visualize_func(dense_trajs, None, env_params, "%s/eval_viz_zfull_dense.png"%(args.viz_dir,), n_rows=5, n_cols=5)
    
    return


'''
# python -m tgpo.goal_reach_ant -e ANT_DEBUG --hiddens 512 512 512 --n_test_env 64 -T 5120000
'''

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Run timed waypoint RL for STL tasks")
    parser.add_argument("--seed", type=int, default=1007)
    parser.add_argument("--exp_name", '-e', type=str, default="llm_DEBUG")
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--cpu", action='store_true', default=False)
    parser.add_argument("--test", action='store_true', default=False)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hiddens", type=int, nargs="+", default=[512, 512])
    parser.add_argument("--num_envs", '-N', type=int, default=512)
    parser.add_argument("--total_timesteps", '-T', type=int, default=5e7)
    parser.add_argument("--print_freq", type=int, default=50)     # 50
    parser.add_argument("--viz_freq", type=int, default=1)     # 5000
    parser.add_argument("--save_freq", type=int, default=1)
    parser.add_argument("--suffix", type=str, default=None)
    parser.add_argument("--net_pretrained_path", '-P', type=str, default=None)    
    parser.add_argument("--u_max", type=float, default=1.0)
    
    parser.add_argument("--progress_reward", type=float, default=20.0)
    parser.add_argument("--reward_dist", type=float, default=0.2)
    
    parser.add_argument("--lr_schedule", action='store_true', default=False)
    parser.add_argument("--mid_lr_schedule", action='store_true', default=False)
    parser.add_argument("--activation", type=str, default='relu', choices=["tanh", "relu"])
    parser.add_argument("--nt", type=int, default=100)
    parser.add_argument("--dt", type=float, default=0.2)
    
    parser.add_argument("--noise_scale", type=float, default=0.0)
    parser.add_argument("--n_chunks", type=int, default=1)
    parser.add_argument("--n_test_env", type=int, default=4096)
    
    
    parser.add_argument("--debug", action='store_true', default=False)
    parser.add_argument("--freq_viz", action='store_true', default=False)
    
    parser.add_argument("--healthy_reward", type=float, default=1.0)
    parser.add_argument("--dist_reward", type=float, default=5.0)
    
    parser.add_argument("--velocity_reward", action='store_true', default=False)
    parser.add_argument("--forward_reward_scale", type=float, default=10.0)    
    
    parser.add_argument("--goal_radius", type=float, default=10.0)
    parser.add_argument("--goal_radius_min", type=float, default=1.0)
    parser.add_argument("--ctrl_cost_weight", type=float, default=0.5)
    
    parser.add_argument("--normalized", action='store_true', default=False)
    
    parser.add_argument("--n_frames", type=int, default=10)
    parser.add_argument("--opt_timestep", type=float, default=0.005)
    
    args = parser.parse_args()
    
    N_DIM = 29 + 2
    M_DIM = 8
    STL_N_OBS = 2
    
    t1=time.time()
    main()
    t2=time.time()
    print("Finished in %.3f seconds"%(t2-t1))