"""TGPO environments, PPO training, evaluation, and visualization.

Invoke through :mod:`tgpo.train_tgpo` so runtime settings precede JAX imports.
"""

import os
import logging
logging.getLogger('absl').setLevel(logging.ERROR)

import time
import numpy as np
import tgpo.utils as utils
import chex
import jax
import jax.numpy as jnp
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union
from gymnax.environments import environment, spaces
from functools import partial
from flax.training import checkpoints

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon

import optax
from flax import struct
from gymnax.environments.environment import Environment, EnvState, EnvParams
from flax.core import FrozenDict
from dataclasses import replace
from flax.training.train_state import TrainState
from gymnax.wrappers.purerl import LogWrapper, FlattenObservationWrapper, LogEnvState

import tgpo.scene_utils as scene_utils
import tgpo.jax_stl_core_v1 as jstl

from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from brax import base
from brax import math
from etils import epath
import mujoco
from PIL import Image

from tgpo.networks import ActorCritic, ActorCriticRNN, ScannedRNN
from tgpo.scene_params import SimpleParams
from tgpo.scene_spec import generate_scene

from tgpo.goal_reach_ant import GoalAntState

def wrap_to_pi(angle):   # Wrap angles to [-pi, pi]
    return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi

class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray
    last_done: jnp.ndarray=jnp.zeros((1,))


@struct.dataclass
class SimpleState(EnvState):
    x: jnp.ndarray      # n-dimensional state
    tvar: jnp.ndarray  # k-dimensional tvar

@struct.dataclass
class ComplexState(EnvState):
    state: GoalAntState  # goal ant state
    tvar: jnp.ndarray  # k-dimensional tvar


class MyEnv(Environment[SimpleState, SimpleParams]):
    def dynamics(self, state: SimpleState, action: chex.Array, params: SimpleParams, rng: chex.PRNGKey) -> jnp.ndarray:
        noise = jax.random.normal(rng, shape=state.x.shape) * args.noise_scale
        if args.env == "linear":
            next_x = state.x + params.dt * action + noise
            if args.x_clip:
                x_clip_val = 6
                y_clip_val = 6
                next_x = next_x.at[0].set(jnp.clip(next_x[0], -x_clip_val, x_clip_val))
                next_x = next_x.at[1].set(jnp.clip(next_x[1], -y_clip_val, y_clip_val))
            return next_x
        elif args.env == "unicycle":
            th, v = state.x[2], state.x[3]
            dx = v * jnp.cos(th)
            dy = v * jnp.sin(th)
            dth = action[0] * args.dth_scale
            dv = action[1] * args.dv_scale   # 10.0
            ds = jnp.array([dx, dy, dth, dv])
            next_x = state.x + ds * params.dt
            next_x = next_x.at[2].set((next_x[2] + jnp.pi) % (jnp.pi * 2) - jnp.pi)
            next_x = next_x.at[3].set(jnp.clip(next_x[3], -args.max_v, args.max_v))   # -0.1, 5.0
            if args.x_clip:
                x_clip_val = 6
                y_clip_val = 6
                next_x = next_x.at[0].set(jnp.clip(next_x[0], -x_clip_val, x_clip_val))
                next_x = next_x.at[1].set(jnp.clip(next_x[1], -y_clip_val, y_clip_val))
            return next_x
        elif args.env == "panda":
            raw_next_x = state.x + action * params.dt
            thmin = jnp.array([-166.,-101,-166,-176,-166,-1,-166]) / 180 * jnp.pi
            thmax = jnp.array([166.,101,166,-4,166,215,166]) / 180 * jnp.pi
            next_x = jnp.clip(raw_next_x, thmin, thmax)
            return next_x
        elif args.env == "drone":
            VMAX=args.drone_vmax
            WMAX=args.drone_wmax
            XMAX=args.XMAX
            YMAX=args.YMAX
            ZMAX=args.ZMAX
            """
            Quadrotor 12D dynamics: [x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz]
            Action: 4 motor thrusts (assume normalized)
            Simplified model using flat earth assumption and basic rigid body dynamics.
            """
            g = 9.81 if args.zero_gravity==False else 0.0
            if args.agile:
                m = 0.1  # DECREASED: Lighter drone, accelerates faster
                I = jnp.array([0.005, 0.005, 0.01])  # DECREASED: Lower inertia, rotates much faster
            else:
                m = 0.2 #1.0  # ?~1/(9.8/4/1.2))
                I = jnp.array([0.01, 0.01, 0.02])  # inertia
            L = 0.1  # arm length

            # unpack state
            _, _, _, vx, vy, vz, phi, theta, psi, wx, wy, wz = state.x

            # safe CLIPPING
            epsilon = 0.05
            theta = jnp.clip(theta, -jnp.pi/2 + epsilon, jnp.pi/2 - epsilon)

            if args.zero_gravity:
                thrusts = action
            else:
                thrusts = (action + args.u_max) / 2  # length-4 array # trasform ()->[0, args.u_max]
            total_thrust = jnp.sum(thrusts)

            cphi, sphi = jnp.cos(phi), jnp.sin(phi)
            ctheta, stheta = jnp.cos(theta), jnp.sin(theta)
            cpsi, spsi = jnp.cos(psi), jnp.sin(psi)

            Rz = jnp.array([[cpsi, -spsi, 0], [spsi, cpsi, 0], [0, 0, 1]])
            Ry = jnp.array([[ctheta, 0, stheta], [0, 1, 0], [-stheta, 0, ctheta]])
            Rx = jnp.array([[1, 0, 0], [0, cphi, -sphi], [0, sphi, cphi]])
            R = Rz @ Ry @ Rx

            thrust_world = R @ jnp.array([0, 0, total_thrust / m])
            acc = thrust_world - jnp.array([0, 0, g])

            # Simple torque model
            tau = jnp.array([
                (thrusts[1] - thrusts[3]) * L,  # roll
                (thrusts[2] - thrusts[0]) * L,  # pitch
                (thrusts[0] - thrusts[1] + thrusts[2] - thrusts[3]) * 0.01 * args.yaw_scalar,  # yaw
            ])

            OMEGA_VEC = jnp.array([wx, wy, wz])
            coriolis_term = jnp.cross(OMEGA_VEC, I * OMEGA_VEC)
            ang_acc = (tau - coriolis_term) / I

            # Euler integrator
            dx = jnp.array([
                vx, vy, vz,
                acc[0], acc[1], acc[2],
                wx, wy, wz,
                ang_acc[0], ang_acc[1], ang_acc[2]
            ])

            def euler_dot(phi, theta, omega):
                wx, wy, wz = omega
                cphi, sphi = jnp.cos(phi), jnp.sin(phi)
                ctheta, ttheta = jnp.cos(theta), jnp.tan(theta)

                T = jnp.array([
                    [1, sphi * ttheta, cphi * ttheta],
                    [0, cphi,         -sphi],
                    [0, sphi / ctheta, cphi / ctheta]
                ])
                return T @ omega

            dx = dx.at[6:9].set(euler_dot(phi, theta, jnp.array([wx, wy, wz])))

            next_x = state.x + dx * params.dt

            # CLIPPING
            # ANGLE
            next_x = next_x.at[7].set(jnp.clip(next_x[7], -jnp.pi/2+epsilon, jnp.pi/2-epsilon))  # avoid cos(th) tan(th) become tricky
            next_x = next_x.at[6:9].set(wrap_to_pi(next_x[6:9]))

            if args.x_clip:
                # V
                next_x = next_x.at[3:6].set(jnp.clip(next_x[3:6], -VMAX, VMAX))

                # W
                next_x = next_x.at[9:12].set(jnp.clip(next_x[9:12], -WMAX, WMAX))

                # X
                next_x = next_x.at[0].set(jnp.clip(next_x[0], -XMAX, XMAX))
                next_x = next_x.at[1].set(jnp.clip(next_x[1], -YMAX, YMAX))
                next_x = next_x.at[2].set(jnp.clip(next_x[2], -ZMAX, ZMAX))

            return next_x
        else:
            raise NotImplementedError

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: SimpleState,
        action: Union[int, float, chex.Array],
        params: SimpleParams,
    ) -> Tuple[chex.Array, SimpleState, jnp.ndarray, jnp.ndarray, Dict[Any, Any]]:
        action = jnp.clip(action, -args.u_max, args.u_max)
        key0, key1 = jax.random.split(key)
        x_next = self.dynamics(state, action, params, key0)
        next_state = SimpleState(time=state.time + 1, x=x_next, tvar=state.tvar)
        reward = self.get_reward(state, action, next_state, params)
        done = self.is_terminal(next_state, params)
        obs = self.get_obs(next_state, params)
        return obs, next_state, reward, done, {"obs_st":obs}

    def reset_env(
        self, key: chex.PRNGKey, params: SimpleParams
    ) -> Tuple[chex.Array, SimpleState]:
        # object_name: obj_id, type, x, y, z, dx, dy, dz
        if args.env not in ["panda"]:
            obj_array = params.object_dict["x"]
        if args.env == "linear":
            key0, key1, tvar_key = jax.random.split(key, 3)
            init_x0 = jax.random.uniform(key0, shape=(), minval=obj_array[2]-obj_array[5], maxval=obj_array[2]+obj_array[5])
            init_y0 = jax.random.uniform(key1, shape=(), minval=obj_array[3]-obj_array[6], maxval=obj_array[3]+obj_array[6])
            x0 = jnp.array([init_x0, init_y0])
        elif args.env == "unicycle":
            key0, key1, key2, key3, tvar_key = jax.random.split(key, num=5)
            init_x0 = jax.random.uniform(key0, shape=(), minval=obj_array[2]-obj_array[5], maxval=obj_array[2]+obj_array[5])
            init_y0 = jax.random.uniform(key1, shape=(), minval=obj_array[3]-obj_array[6], maxval=obj_array[3]+obj_array[6])
            init_th0 = jax.random.uniform(key2, shape=(), minval=-jnp.pi, maxval=jnp.pi)
            init_v0 = jax.random.uniform(key3, shape=(), minval=0.0, maxval=0.0*args.max_v)
            x0 = jnp.array([init_x0, init_y0, init_th0, init_v0])
        elif args.env == "panda":
            coeff_low = 0.45
            coeff_high = 0.55
            subkey, tvar_key = jax.random.split(key, num=2)
            thmin = jnp.array([-166.,-101,-166,-176,-166,-1,-166]) / 180 * jnp.pi
            thmax = jnp.array([166.,101,166,-4,166,215,166]) / 180 * jnp.pi
            q0 = jax.random.uniform(subkey, shape=(7,), minval=coeff_low, maxval=coeff_high)
            x0 = q0 * thmin + (1-q0)*thmax
        elif args.env == "drone":
            cube = params.object_dict["x"]
            center = cube[2:5]     # (x, y, z) center
            half_dims = cube[5:8]  # (dx, dy, dz) half side lengths
            subkey, tvar_key = jax.random.split(key, num=2)
            init_pos = jax.random.uniform(
                subkey,
                shape=(3,),
                minval=center - half_dims,
                maxval=center + half_dims
            )
            init_vel = jnp.zeros(3)
            init_rot = jnp.zeros(3)
            init_omega = jnp.zeros(3)
            x0 = jnp.concatenate([init_pos, init_vel, init_rot, init_omega])
        else:
            raise NotImplementedError

        tvar = jax.random.uniform(
            tvar_key,
            shape=(args.n_tvar,),
            minval=params.tvar_range[:, 0],
            maxval=params.tvar_range[:, 1],
        )

        if args.grid:
            tvar = jnp.floor(tvar)

        state = SimpleState(time=0, x=x0, tvar=tvar)
        obs = self.get_obs(state, params)
        return obs, state

    def get_obs(self, state: SimpleState, params: Optional[SimpleParams] = None, key: Optional[chex.PRNGKey] = None) -> chex.Array:
        if args.method=="ours":
            return jnp.concatenate([state.x, state.tvar], axis=-1)
        elif args.method in ["tau-mdp", "rnn", "cem", "grad", "f-mdp"]:
            return state.x
        else:
            raise NotImplementedError

    def get_reward(self, state: SimpleState, action: jnp.ndarray, next_state: SimpleState, params: SimpleParams):
        return jnp.array([0.0])

    def is_terminal(self, state: SimpleState, params: SimpleParams) -> jnp.ndarray:
        return state.time >= params.nt


class TimeAnt(PipelineEnv):
    def __init__(self, extra_scene=None, **kwargs):
        path = epath.Path(__file__).parent / 'custom_envs/xmls/ant_stl.xml'
        xml_str = scene_utils.handle_extra_scene(path, extra_scene, solid=args.solid, test=args.test)
        sys = mjcf.loads(xml_str)

        self.path = path
        self.xml_str = xml_str

        sys = sys.tree_replace({'opt.timestep': args.opt_timestep})
        n_frames = args.n_frames

        sys = sys.replace(
            actuator=sys.actuator.replace(
                gear=200 * jnp.ones_like(sys.actuator.gear)
            )
        )
        kwargs['n_frames'] = kwargs.get('n_frames', n_frames)

        super().__init__(sys=sys, backend="positional", **kwargs)

        self._ctrl_cost_weight = args.ctrl_cost_weight
        self._use_contact_forces = False
        self._contact_cost_weight = 5e-4
        self._healthy_reward = args.healthy_reward
        self._terminate_when_unhealthy = False # TODO
        self._healthy_z_range = (0.2, 1.0)
        self._contact_force_range = (-1.0, 1.0)
        self._reset_noise_scale = args.reset_noise_scale
        self._exclude_current_positions_from_observation = False

        # TODO (Yue)
        self._goal_radius = args.goal_radius
        self._goal_radius_min = args.goal_radius_min

        obj_array = extra_scene.object_dict["x"]
        self._x_min = obj_array[2] - obj_array[5]
        self._x_max = obj_array[2] + obj_array[5]
        self._dx = obj_array[5] * args.dx_scale
        self._y_min = obj_array[3] - obj_array[6]
        self._y_max = obj_array[3] + obj_array[6]
        self._dy = obj_array[6] * args.dx_scale

    def reset(self, rng: jax.Array) -> State:
        rng, rng1, rng2 = jax.random.split(rng, 3)
        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        q = self.sys.init_q + jax.random.uniform(
            rng1, (self.sys.q_size(),), minval=low, maxval=hi
        )
        qd = hi * jax.random.normal(rng2, (self.sys.qd_size(),))

        rng2, key0, key1 = jax.random.split(rng2, 3)
        init_x0 = jax.random.uniform(key0, shape=(), minval=-self._dx, maxval=self._dx)
        init_y0 = jax.random.uniform(key1, shape=(), minval=-self._dy, maxval=self._dy)
        dx0 = jnp.array([init_x0, init_y0])
        q = q.at[:2].set(q[:2] + dx0[:2])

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

        return GoalAntState(pipeline_state, obs, reward, done, metrics, {"goal_xy":goal_xy}, goal_xy)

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
            healthy_reward = self._healthy_reward   # TODO changed to * is_healthy
        else:
            healthy_reward = self._healthy_reward * is_healthy
        ctrl_cost = self._ctrl_cost_weight * jnp.sum(jnp.square(action))

        obs = self._get_obs(pipeline_state)
        obs = jnp.concatenate([obs, state.goal])

        tracking_dist = jnp.linalg.norm(obs[:2]-state.goal)
        goal_vector = state.goal - obs[:2]
        velocity_vector = jnp.array([velocity[0], velocity[1]])
        reward_forward = jnp.dot(velocity_vector, goal_vector)/jnp.clip(jnp.linalg.norm(goal_vector), 1e-4, 1e4)
        tracking_reward2 = args.forward_reward_scale * reward_forward

        reached_goal = tracking_dist < 0.3
        reward = tracking_reward2 + healthy_reward - ctrl_cost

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
        return jnp.concatenate([qpos] + [qvel])


class MyBraxGymnaxWrapper:
    def __init__(self, env, episode_length=1000, action_repeat=1, low_train_state=None, low_normalize_wrapper=None):
        self._env = env
        self.action_size = env.action_size
        self.observation_size = (env.observation_size,)
        self.sys = self._env.sys
        self.dt = self._env.dt

        self.low_train_state = low_train_state
        self.low_normalize_wrapper = low_normalize_wrapper

    def reset(self, key, params=None):
        state = self._env.reset(key)
        # t-sampling
        subkey, tvar_key = jax.random.split(key, num=2)
        tvar = jax.random.uniform(
            tvar_key,
            shape=(args.n_tvar,),
            minval=params.tvar_range[:, 0],
            maxval=params.tvar_range[:, 1],
        )
        tvar = jnp.floor(tvar)
        state = ComplexState(time=0, state=state, tvar=tvar)
        obs = self.get_obs(state, params)
        return obs, state

    def step(self, key, state, action, params=None):
        # # TODO use a time-freq-hold
        action = jnp.clip(action, -args.u_max, args.u_max)
        if args.e2e_grad:
            _state_raw = state.state
            next_state = self._env.step(_state_raw, action)
            next_state = ComplexState(time=state.time+1, state=next_state, tvar=state.tvar)
            obs = self.get_obs(next_state, params)
            new_info = next_state.state.info
            waypoint = jnp.zeros((2,))
            new_info["goal_xy"] = waypoint
        else:
            _state_raw = state.state
            waypoint = _state_raw.obs[:2] + action[:2] * args.action_gain
            def low_level_step_fn(carry_state, _):
                curr_obs_aug = jnp.concatenate([carry_state.obs[:29], waypoint], axis=-1)
                low_level_action_dist, _ = self.low_train_state.apply_fn(self.low_train_state.params, self.low_normalize_wrapper(curr_obs_aug))
                next_carry_state = self._env.step(carry_state, low_level_action_dist.loc)
                return next_carry_state, None
            next_state, _ = jax.lax.scan(low_level_step_fn, _state_raw, None, length=args.hold_n)

            next_state = ComplexState(time=state.time+1, state=next_state, tvar=state.tvar)
            obs = self.get_obs(next_state, params)
            # TODO make rewards
            new_info = next_state.state.info
            new_info["goal_xy"] = waypoint
        return obs, next_state, next_state.state.reward, next_state.state.done > 0.5, new_info #{}

    def get_obs(self, state, params):
        if args.method=="ours":
            return jnp.concatenate([state.state.obs[:29], state.tvar], axis=-1)
        elif args.method in ["tau-mdp", "rnn", "cem", "grad", "f-mdp"]:
            return state.state.obs[:29]
        else:
            raise NotImplementedError


    def observation_space(self, params):
        return spaces.Box(low=-jnp.inf, high=jnp.inf, shape=(self._env.observation_size,))

    def action_space(self, params):
        return spaces.Box(low=-1.0, high=1.0, shape=(self._env.action_size,))


@struct.dataclass
class AugmentedSTLState:
    env_state: environment.EnvState
    F: Any                      # Augmented state (STL memory, buffers, timers)

class AugmentedSTLWrapper:
    def __init__(
        self,
        env: environment.Environment,
        obs_dim: int,
        act_dim: int,
        T_max: int,
        reset_fn: Callable[[], chex.Array], # f_0=...
        trans_fn: Callable[[chex.Array, Any], Any],     # f_{t+1} = T(s_{t+1}, f_t) / T(s_t, None)
        reward_fn: Callable[[chex.Array, Any,], float],  # r_{t+1} = R(s_{t+1}, f_{t+1})
    ):
        self._env = env
        self.flag_dim = reset_fn().size
        self.stl_obs_dim = obs_dim
        self.obs_dim = obs_dim + self.flag_dim
        self.act_dim = act_dim
        self.T_max = T_max
        self.reset_fn = reset_fn
        self.trans_fn = trans_fn
        self.reward_fn = reward_fn

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(
        self, key: chex.PRNGKey, params: Optional[environment.EnvParams] = None
    ) -> Tuple[chex.Array, AugmentedSTLState]:
        obs, env_state = self._env.reset(key, params)

        # TODO Maybe we should separate this part out!
        F_0 = self.reset_fn()   # F_0 = self.trans_fn(obs, jx)  #PREVIOUS
        obs = jnp.concat([obs, F_0], axis=-1)
        return obs, AugmentedSTLState(
            env_state=env_state,
            F=F_0,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: AugmentedSTLState,
        action: Union[int, float],
        params: Optional[environment.EnvParams] = None,
    ) -> Tuple[chex.Array, AugmentedSTLState, float, bool, dict]:
        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action, params
        )
        if args.env=="ant":
            env_obs_st = obs
        else:
            env_obs_st = info["obs_st"]

        F_tp1 = self.trans_fn(env_obs_st, state.F, params)
        total_reward = self.reward_fn(env_obs_st, F_tp1, params)
        F_reset = self.reset_fn()
        F_fused = jax.lax.select(done, F_reset, F_tp1)

        obs = jnp.concat([obs, F_fused], axis=-1)
        new_state = AugmentedSTLState(
            env_state=env_state,
            F=F_fused,
        )

        return obs, new_state, total_reward, done, info


def add_env_wrappers(env, env_params, reset_fn_impl, trans_fn_impl, reward_fn_impl):
    if args.method=="ours":
        obs_dim = env_params.n_dim
    else:
        obs_dim = env_params.n_dim - env_params.n_tvar
    env = AugmentedSTLWrapper(
        env, obs_dim=obs_dim,
        act_dim=env_params.m_dim,
        T_max=env_params.nt,
        reset_fn=reset_fn_impl,
        trans_fn=trans_fn_impl,
        reward_fn=reward_fn_impl)
    env = LogWrapper(env)
    return env


def choose_actor_critic(env, env_params, config):
    if USE_DISCRETE:
        assert args.method != "rnn"
        return ActorCritic(4, hiddens=args.hiddens, activation=config["ACTIVATION"], is_discrete=True)
    else:
        if args.method == "rnn":
            return ActorCriticRNN(M_DIM, activation=config["ACTIVATION"], hidden_dim=config["RNN_HIDDEN_DIM"])
        else:
            return ActorCritic(M_DIM, hiddens=args.hiddens, activation=config["ACTIVATION"], is_discrete=False)


def make_aug_functions(params, ap_vals_func):
    obs_dim, n_tvar, n_reach, n_invar = params.n_dim, params.n_tvar, params.n_reach, params.n_invar
    if args.method!="ours":
        obs_dim = obs_dim - n_tvar

    if args.method=="ours":
        def tgpo_reset_fn():
            # x, y, tvars, (t, ap_flags)
            n_aps = n_reach + n_invar
            timer = jnp.zeros(1)
            progress_idx = jnp.zeros(1)
            pg_end_idx = jnp.zeros(1)
            ap_flag = jnp.zeros(n_reach)
            ap_held = jnp.ones(n_invar)
            return jnp.concatenate([timer, progress_idx, progress_idx, pg_end_idx, pg_end_idx, ap_flag, ap_held], axis=-1)

        def tgpo_trans_fn(S_curr, F_prev, params):
            tvar = S_curr[obs_dim-n_tvar:obs_dim]
            apt_val = params.apt_w1 @ tvar + params.apt_b1
            apt_val2 = params.apt_w2 @ tvar + params.apt_b2

            # state unpack
            t_prev = F_prev[0:1]
            progress_idx_prev = F_prev[1:2]
            progress_idx_prev_prev = F_prev[2:3]
            pg_end_idx_prev = F_prev[3:4]
            pg_end_idx_prev_prev = F_prev[4:5]
            ap_flag_prev = F_prev[5:5+n_reach]
            ap_held_prev = F_prev[5+n_reach:5+n_reach+n_invar]
            t_curr = t_prev + 1.0

            # time vars
            ap_vals = ap_vals_func(S_curr)
            apt_val_int = jnp.floor(apt_val).astype(jnp.int32)
            apt_val2_int = jnp.floor(apt_val2).astype(jnp.int32)

            # reachability (open)
            ap_flag_curr = jnp.where(
                jnp.logical_and(ap_vals[:n_reach]>0, jnp.abs(jnp.floor(t_curr).astype(jnp.int32)-apt_val_int[:n_reach])<=args.t_buf),
                1,
                ap_flag_prev)

            # reachability (close)
            SAFE_THRES=0.05
            ap_flag_curr = jnp.where(
                jnp.logical_and(ap_vals[:n_reach]>0, jnp.abs(jnp.floor(t_curr).astype(jnp.int32)-apt_val2_int[:n_reach])<=args.t_buf),
                (ap_flag_curr==1) * 2,
                ap_flag_curr)
            if n_invar==0:
                ap_held_curr = jnp.ones(n_invar)
                ok_to_proceed = 1
            else:
                ap_held_curr = jnp.where(
                    jnp.logical_and(ap_vals[n_reach:]<SAFE_THRES, jnp.logical_and(t_curr>=apt_val_int[n_reach:], t_curr<=apt_val2_int[n_reach:])),
                    -1,
                    ap_held_prev)
                ok_to_proceed = jnp.where(jnp.min(ap_held_curr)>0, 1, 0)

            # progress
            sorted_index = jnp.argsort(apt_val_int[:n_reach])
            if args.safe_proceed:
                progress_idx_curr = jnp.where(ap_flag_curr[sorted_index[(progress_idx_prev).astype(jnp.int32)]]==1,
                                            jnp.clip(progress_idx_prev+ok_to_proceed, 0, n_reach),
                                            progress_idx_prev)

                pg_end_idx_curr = jnp.where(ap_flag_curr[sorted_index[(pg_end_idx_prev).astype(jnp.int32)]]==2,
                                            jnp.clip(pg_end_idx_prev+ok_to_proceed, 0, n_reach),
                                            pg_end_idx_prev)
            else:
                progress_idx_curr = jnp.where(ap_flag_curr[sorted_index[(progress_idx_prev).astype(jnp.int32)]]==1,
                                            jnp.clip(progress_idx_prev+1, 0, n_reach),
                                            progress_idx_prev)

                pg_end_idx_curr = jnp.where(ap_flag_curr[sorted_index[(pg_end_idx_prev).astype(jnp.int32)]]==2,
                                            jnp.clip(pg_end_idx_prev+1, 0, n_reach),
                                            pg_end_idx_prev)

            return jnp.concatenate([t_curr, progress_idx_curr, progress_idx_prev, pg_end_idx_curr, pg_end_idx_prev, ap_flag_curr, ap_held_curr], axis=0)

        def tgpo_reward_fn(S_curr, F_curr, params):
            t_curr = F_curr[0:1]
            progress_idx_curr = F_curr[1:2]
            progress_idx_prev = F_curr[2:3]
            pg_end_idx_curr = F_curr[3:4]
            pg_end_idx_prev = F_curr[4:5]
            ap_flag_curr = F_curr[5:5+n_reach]
            ap_held_curr = F_curr[5+n_reach:5+n_reach+n_invar]

            tvar = S_curr[obs_dim-n_tvar:obs_dim]
            apt_val = params.apt_w1 @ tvar + params.apt_b1
            apt_val_int = jnp.floor(apt_val).astype(jnp.int32)
            sorted_index = jnp.argsort(apt_val_int[:n_reach])

            ap_vals = ap_vals_func(S_curr)

            if args.fixed_time:
                sorted_times = apt_val_int[sorted_index]
                subgoal_idx_sorted = jnp.searchsorted(sorted_times, t_curr[0])
                subgoal_idx = sorted_index[jnp.clip(subgoal_idx_sorted, 0, n_reach - 1)]
                reward_dist = ap_vals[subgoal_idx] * args.reward_dist
            elif args.hybrid_d:
                sorted_times = apt_val_int[sorted_index]
                subgoal_idx_sorted = jnp.searchsorted(sorted_times, t_curr[0])
                subgoal_idx = sorted_index[jnp.clip(subgoal_idx_sorted, 0, n_reach - 1)]
                apt_val2 = params.apt_w2 @ tvar + params.apt_b2
                apt_val2_int = jnp.floor(apt_val2).astype(jnp.int32)
                original_r_dist=ap_vals[sorted_index[(pg_end_idx_prev[0]).astype(jnp.int32)]] * args.reward_dist

                curr_idx = pg_end_idx_prev[0]
                reward_dist = jnp.where(curr_idx==subgoal_idx,
                                        original_r_dist,
                                        jnp.where(curr_idx>subgoal_idx, 0.0, -10.0))
            else:
                reward_dist = ap_vals[sorted_index[(pg_end_idx_prev[0]).astype(jnp.int32)]] * args.reward_dist

            if n_invar==0:
                penalty_violation = 0
            else:
                penalty_violation = jnp.where(jnp.min(ap_held_curr)<0, args.inv_penalty, 0)

            reward_progress1 = (progress_idx_curr[0]-n_reach)*1 + jnp.where(progress_idx_curr[0]>progress_idx_prev[0], args.progress_reward, 0)
            reward_progress2 = (pg_end_idx_curr[0]-n_reach * args.progress_baseline)*args.progress_gap_penalty + jnp.where(pg_end_idx_curr[0]>pg_end_idx_prev[0], args.progress_reward, 0)
            reward_progress = reward_progress2
            if n_invar==0:
                success = jnp.where(jnp.logical_and(t_curr[0]==params.nt, pg_end_idx_prev[0]==n_reach), args.success_reward, 0)
            else:
                success = jnp.where(jnp.logical_and(jnp.logical_and(t_curr[0]==params.nt, pg_end_idx_prev[0]==n_reach), jnp.min(ap_held_curr)>0), args.success_reward, 0)

            final_reward = reward_dist + penalty_violation + reward_progress + success
            return final_reward * args.reward_weight

        return tgpo_reset_fn, tgpo_trans_fn, tgpo_reward_fn
    elif args.method=="tau-mdp":
        hist_len = params.nt * obs_dim
        def tau_mdp_reset_fn():  # store (T-1)*k+1 state
            return jnp.zeros(hist_len + 1)

        def tau_mdp_trans_fn(S_curr, F_prev, params):
            hist_prev = F_prev[:hist_len]
            t_prev    = F_prev[hist_len:]
            return jnp.concatenate([hist_prev[obs_dim:], S_curr, t_prev+1.0], axis=0)

        def tau_mdp_reward_fn(S_curr, F_curr, params):
            return jnp.mean(F_curr * 0.0) + jnp.mean(S_curr * 0.0)  # zero

        return tau_mdp_reset_fn, tau_mdp_trans_fn, tau_mdp_reward_fn
    elif args.method == "f-mdp":
        n_Fs, n_Gs = params.n_Fs, params.n_Gs
        def f_mdp_reset_fn():  # store (T-1)*k+1 state
            return jnp.zeros(n_Fs + n_Gs + 1)

        def f_mdp_trans_fn(S_curr, F_prev, params):
            flags = F_prev
            ap_vals = ap_vals_func(S_curr)
            t = flags[n_Fs+n_Gs:]
            tau_ranges=params.tau_ranges
            global_a = params.t_start
            global_b = params.t_end

            FF = flags[:n_Fs]
            new_FF = jnp.where(ap_vals[:n_Fs]>0, jnp.ones(n_Fs), jnp.maximum(FF-1/(params.taus[:n_Fs]+1), jnp.zeros(n_Fs)))
            GG = flags[n_Fs:n_Fs+n_Gs]
            new_GG = jnp.where(ap_vals[n_Fs:n_Fs+n_Gs]>0, jnp.minimum(GG+1/(params.taus[n_Fs:n_Fs+n_Gs]+1), jnp.ones(n_Gs)), jnp.zeros(n_Gs))
            new_FFGG = jnp.concatenate([new_FF, new_GG], axis=0)
            new_FFGG_final = jnp.select(
                condlist=[
                    t<global_a+tau_ranges[:,0],
                    t>global_b+tau_ranges[:,1],
                    jnp.logical_and(t>=global_a+tau_ranges[:,0], t<=global_b+tau_ranges[:,1])],
                choicelist=[
                    jnp.zeros(n_Fs + n_Gs),
                    flags[:n_Fs+n_Gs],
                    new_FFGG
                ]
            )

            new_flags = jnp.concatenate([new_FFGG_final, t+1.0], axis=0)
            return new_flags

        def f_mdp_reward_fn(S_curr, F_curr, params):
            flags = F_curr
            ap_vals = ap_vals_func(S_curr)

            tau_ranges=params.tau_ranges
            global_a = params.t_start
            global_b = params.t_end
            max_horizon = jnp.max(tau_ranges[:,1])+global_a

            FF = flags[:n_Fs]
            GG = flags[n_Fs:n_Fs+n_Gs]
            FF_sat = jnp.logical_or(FF>0, ap_vals[:n_Fs]>0)
            GG_sat = jnp.logical_and(GG==1, ap_vals[n_Fs:n_Fs+n_Gs]>0)
            sat = jnp.concatenate([FF_sat, GG_sat], axis=0)
            sat = jnp.mean(sat, axis=0)
            t = F_curr[n_Fs+n_Gs]
            reward = jnp.where(jnp.logical_and(t>=max_horizon, t<=max_horizon+global_b-global_a), jnp.exp(args.fmdp_beta * sat), jnp.zeros(1))
            return jnp.mean(reward)  # zero

        return f_mdp_reset_fn, f_mdp_trans_fn, f_mdp_reward_fn
    elif args.method in ["rnn", "cem", "grad"]:
        def _reset_fn():  # store (T-1)*k+1 state
            return jnp.zeros(1)

        def _trans_fn(S_curr, F_prev, params):
            return F_prev + 1 / args.nt

        def _reward_fn(S_curr, F_curr, params):
            return jnp.mean(F_curr * 0.0)

        return _reset_fn, _trans_fn, _reward_fn


def make_env_step_pure(env, env_params, local_n_envs, normalize_wrapper):
    def _env_step_grad(runner_state, unused):
        train_state, env_state, last_obs, rng = runner_state

        # SELECT ACTION
        rng, _rng = jax.random.split(rng)
        pi, value = train_state.apply_fn(train_state.params, normalize_wrapper(last_obs))
        action = pi.loc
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

    # RNN:
    def _env_step_rnn(runner_state, unused):
        train_state, env_state, last_obs, last_done, hstate, rng = runner_state
        rng, _rng = jax.random.split(rng)
        ac_in = (last_obs[np.newaxis, :], last_done[np.newaxis, :])
        hstate, pi, value = train_state.apply_fn(train_state.params, hstate, ac_in)
        action = pi.sample(seed=_rng)
        log_prob = pi.log_prob(action)
        value, action, log_prob = value.squeeze(0), action.squeeze(0), log_prob.squeeze(0)

        rng, _rng = jax.random.split(rng)
        rng_step = jax.random.split(_rng, local_n_envs)
        obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0,0,0,None))(rng_step, env_state, action, env_params)

        transition = Transition(last_done, action, value, reward, log_prob, last_obs, info, done)
        runner_state = (train_state, env_state, obsv, done, hstate, rng)
        return runner_state, transition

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

    if args.method=="grad":
        return _env_step_grad
    elif args.method=="rnn":
        return _env_step_rnn
    else:
        return _env_step_mlp

### this works for tau-mdp only for ant env
def make_env_step_pure_last(env, env_params, local_n_envs, normalize_wrapper):
    # have a method that only store last state
    def _env_step_mlp_last(runner_state, unused):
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
        # TODO HARD_CODED HERE
        transition = Transition(
            done, action, value, reward, log_prob, last_obs[:, :29], info, done
        )
        runner_state = (train_state, env_state, obsv, rng)
        return runner_state, transition
    return _env_step_mlp_last


### this works for tau-mdp only for unicycle env
def make_env_step_pure_last_unicycle(env, env_params, local_n_envs, normalize_wrapper):
    # have a method that only store last state
    def _env_step_mlp_last(runner_state, unused):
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
        # TODO HARD_CODED HERE
        transition = Transition(
            done, action, value, reward, log_prob, last_obs[:, :4], info, done
        )
        runner_state = (train_state, env_state, obsv, rng)
        return runner_state, transition
    return _env_step_mlp_last



# TODO(Yue)
def log_prior_fn(tvars, obs, env_params):
    return 1.0

def log_prob_fn(tvars, obs, env_params, train_state, normalize_wrapper):
    n_dim = env_params.n_dim
    n_tvar = env_params.n_tvar
    obs_static_prefix = obs[:n_dim - n_tvar]
    obs_static_suffix = obs[n_dim:]
    full_obs = jnp.concatenate([obs_static_prefix, tvars, obs_static_suffix])
    _, value = train_state.apply_fn(train_state.params, normalize_wrapper(full_obs))
    final_value = value * log_prior_fn(tvars, obs, env_params) * args.value_scale
    return final_value * 1.0


def get_tvars_pure(tmp_train_state, tmp_obs, tmp_rng, env_params, args, NUM_ENVS, update_step_i, n_updates, normalize_wrapper):
    # use MCMC to find the best set of obs[:, 2:2+env_params.n_tvar] so that the last_val is the largest, and then return as new_tvars=obs[:, 2:2+env_params.n_tvar]
    # constraints for tvars: tvar_range[i,0]<=tvars[:,i]<=tvar_range[i,1]
    # use random_seed here tmp_rng for reproducibility
    # use jax code and make sure this is fast
    n_dim = env_params.n_dim
    n_tvar = env_params.n_tvar
    tvar_range = env_params.tvar_range
    num_warmup_steps = args.num_warmup_steps
    num_samples = args.num_samples
    total_steps = num_warmup_steps + num_samples
    low_bounds = tvar_range[:, 0].astype(jnp.int32)
    high_bounds = tvar_range[:, 1].astype(jnp.int32)

    def _get_tvars_single(obs, rng):
        # The core Metropolis-Hastings step for discrete variables.
        def _custom_rmh_step(rng_key, current_tvars, current_log_prob):
            proposal_rng, choice_rng, acceptance_rng = jax.random.split(rng_key, 3)

            # 1. Randomly pick one tvar to move up/down within clipping
            tvar_to_change_idx = jax.random.randint(proposal_rng, (), 0, n_tvar)
            move = jax.random.choice(choice_rng, jnp.array([-1, 1]))
            proposal = current_tvars.at[tvar_to_change_idx].add(move)
            proposal = jnp.clip(proposal, low_bounds, high_bounds)

            # 2. Calculate acceptance probability.
            proposal_log_prob = log_prob_fn(proposal, obs, env_params, tmp_train_state, normalize_wrapper)
            log_acceptance_ratio = proposal_log_prob - current_log_prob

            # 3. Decide whether to accept or reject.
            u = jax.random.uniform(acceptance_rng)
            accept = jnp.log(u) < log_acceptance_ratio
            next_tvars = jnp.where(accept, proposal, current_tvars)
            next_log_prob = jnp.where(accept, proposal_log_prob, current_log_prob)
            return next_tvars, next_log_prob, accept

        # prep for-loop
        def one_step(carry, _):
            current_tvars, current_log_prob, rng = carry
            step_rng, next_rng = jax.random.split(rng)
            next_tvars, next_log_prob, is_accepted = _custom_rmh_step(step_rng, current_tvars, current_log_prob)
            return (next_tvars, next_log_prob, next_rng), (next_tvars, next_log_prob, is_accepted)

        # run the entire MCMC chain (temporally)
        initial_tvars = obs[n_dim - n_tvar:n_dim].astype(jnp.int32)
        initial_log_prob = log_prob_fn(initial_tvars, obs, env_params, tmp_train_state, normalize_wrapper)
        initial_carry = (initial_tvars, initial_log_prob, rng)
        _, (all_sampled_tvars, all_sampled_log_probs, all_accepted) = jax.lax.scan(one_step, initial_carry, None, length=total_steps)

        final_tvars_samples = all_sampled_tvars[num_warmup_steps:]
        final_log_probs = all_sampled_log_probs[num_warmup_steps:]
        best_idx = jnp.argmax(final_log_probs)
        best_tvars = final_tvars_samples[best_idx]

        infos={}
        return best_tvars.astype(jnp.float32), final_log_probs[best_idx], all_sampled_log_probs[0], infos

    vmap_rng, choice_rng = jax.random.split(tmp_rng)
    rngs_for_vmap = jax.random.split(vmap_rng, NUM_ENVS)
    init_tvars = tmp_obs[:, n_dim - n_tvar:n_dim]
    new_tvars, new_values, init_values, tvars_infos = jax.vmap(_get_tvars_single, in_axes=(0, 0))(tmp_obs, rngs_for_vmap)

    if args.mcmc_schedule:
        progress = jnp.clip(update_step_i-args.mcmc_start, 0, n_updates-args.mcmc_start) * 1.0 / (n_updates-args.mcmc_start)
        start_prob = args.start_prob
        end_prob = args.end_prob
        mcmc_take_old_prob = start_prob * (1 - progress) + end_prob * progress
    else:
        mcmc_take_old_prob = args.mcmc_prob
    choice_mask = jax.random.uniform(choice_rng, (NUM_ENVS, 1)) > mcmc_take_old_prob
    final_tvars = jnp.where(choice_mask, new_tvars, init_tvars)
    final_values = jnp.where(choice_mask[:,0], new_values, init_values)

    return final_tvars, final_values, tvars_infos

def update_env_state(train_state, tmp_env_state, tmp_obs, rng, env_params, updated_tvars):
    tmp_obs = tmp_obs.at[:, env_params.n_dim-env_params.n_tvar:env_params.n_dim].set(updated_tvars)
    old_aug_S = tmp_env_state.env_state
    old_S = old_aug_S.env_state
    new_env_state = SimpleState(x=old_S.x, tvar=updated_tvars, time=old_S.time)
    tmp_env_state = LogEnvState(AugmentedSTLState(
            env_state=new_env_state, F=old_aug_S.F)
            , tmp_env_state.episode_returns, tmp_env_state.episode_lengths, tmp_env_state.returned_episode_returns, tmp_env_state.returned_episode_lengths)
    runner_state = (train_state, tmp_env_state, tmp_obs, rng)
    return runner_state

def update_env_state_ant(train_state, tmp_env_state, tmp_obs, rng, env_params, updated_tvars):
    tmp_obs = tmp_obs.at[:, env_params.n_dim-env_params.n_tvar:env_params.n_dim].set(updated_tvars)
    old_aug_S = tmp_env_state.env_state
    old_S = old_aug_S.env_state
    new_env_state = ComplexState(state=old_S.state, tvar=updated_tvars, time=old_S.time)
    tmp_env_state = LogEnvState(AugmentedSTLState(
            env_state=new_env_state, F=old_aug_S.F)
            , tmp_env_state.episode_returns, tmp_env_state.episode_lengths, tmp_env_state.returned_episode_returns, tmp_env_state.returned_episode_lengths)
    runner_state = (train_state, tmp_env_state, tmp_obs, rng)
    return runner_state

def update_env_state_ant_no_tvars(train_state, tmp_env_state, tmp_obs, rng, env_params):
    old_aug_S = tmp_env_state.env_state
    old_S = old_aug_S.env_state
    new_env_state = ComplexState(state=old_S.state, tvar=old_S.tvar, time=old_S.time)
    tmp_env_state = LogEnvState(AugmentedSTLState(
            env_state=new_env_state, F=old_aug_S.F)
            , tmp_env_state.episode_returns, tmp_env_state.episode_lengths, tmp_env_state.returned_episode_returns, tmp_env_state.returned_episode_lengths)
    runner_state = (train_state, tmp_env_state, tmp_obs, rng)
    return runner_state


def make_ppo(env, env_params, config, jax_stl, normalize_wrapper):
    # TRAIN LOOP
    USE_GRAD = args.method=="grad"
    USE_RNN = args.method=="rnn"
    USE_CEM = args.method=="cem"
    def train_step_fn(carry, num_updates_per_chunk):
        if USE_CEM:
            train_state, mean_params, std_params, env_state, last_obs, rng = carry
        else:
            if args.keep_top_tvars:
                train_state, env_state, last_obs, rng, last_tvars, last_tvars_val = carry
            else:
                train_state, env_state, last_obs, rng = carry
        if USE_GRAD:
            start_step_idx = train_state.step
        elif USE_CEM:
            start_step_idx = train_state.step
        else:
            start_step_idx = train_state.step // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])

        def _update_step_grad(runner_state_aug, unused):
            for_idx, runner_state = runner_state_aug
            train_state, env_state, last_obs, rng = runner_state
            def _loss_fn(_params, rng):
                def rollout_scan(_rng):
                    def step_fn(carry, unused):
                        last_obs, state, rng_loc = carry
                        rng_loc, skey = jax.random.split(rng_loc)
                        pi, value = train_state.apply_fn(_params, last_obs)
                        action = pi.loc
                        obsv, state_next, reward, done, info = env.step(skey, state, action, env_params)
                        transition = Transition(
                            done, action, value, reward, jnp.array([0.0]), last_obs, info, done
                        )
                        runner_state = (obsv, state_next, rng_loc)
                        return runner_state, transition

                    obsv, env_state = env.reset(_rng, env_params)
                    runner_state, traj_batch = jax.lax.scan(step_fn, (obsv, env_state, _rng), None, config["NUM_STEPS"])
                    return runner_state, traj_batch
                rng, *rngs = jax.random.split(rng, config["NUM_ENVS"]+1)
                rngs = jnp.stack(rngs)
                _, traj_batch = jax.vmap(rollout_scan, out_axes=(0, 1))(rngs)

                # COMPUTE TRAJ PENALTY/REWARD
                penalty = jnp.where(jnp.max(jnp.abs(traj_batch.action), axis=-1)>args.u_max, args.u_penalty, 0.0)

                score = jax.vmap(jax_stl.jitted_call, in_axes=(1, None, None))(traj_batch.obs[:, :, :STL_N_OBS], False, args.temperature)[:, 0]
                loss = jnp.mean(-penalty)+jnp.mean(jax.nn.relu(0.5-score))
                return loss, (penalty, score, traj_batch, env_state, last_obs, rng)

            # TODO update nn_params `train_state` based on loss (with lr, update iters, ...)
            grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
            (loss, (penalty, score, traj_batch, env_state, last_obs, rng)), grads = grad_fn(train_state.params, rng)
            train_state = train_state.apply_gradients(grads=grads)
            traj_batch = traj_batch._replace(reward=penalty)
            stl_reward = score * args.stl_reward
            new_reward = traj_batch.reward.at[-1].set(stl_reward+traj_batch.reward[-1])
            traj_batch = traj_batch._replace(reward=new_reward)
            stl_rate = jnp.mean(score>0)
            new_info = traj_batch.info
            new_info["returned_episode_returns"] = compute_episodic_return(reward=traj_batch.reward, done=traj_batch.done)
            traj_batch = traj_batch._replace(info=new_info)

            def _print():
                jax.debug.print("Grad Training [{}/{}] loss:{} STL rate: {}", for_idx, int(config["NUM_UPDATES"]), loss, stl_rate)
                return 0
            jax.lax.cond(freq_triggered_jax(for_idx, config["TRAIN_PRINT_FREQ"], config["NUM_UPDATES"]), _print, lambda: 0)

            metric = traj_batch.info
            metric["stl_rate"] = stl_rate

            if args.debug or args.freq_viz:
                metric["state"] = traj_batch.obs
                metric["action"] = traj_batch.action
                metric["reward"] = traj_batch.reward

            runner_state = train_state, env_state, last_obs, rng
            return (for_idx+1, runner_state), metric


        def _update_step_cem(runner_state_aug, unused):
            for_idx, runner_state = runner_state_aug
            train_state, mean_params, std_params, env_state, last_obs, rng = runner_state
            flat_mean, tree_def = jax.tree_util.tree_flatten(mean_params)
            flat_std, _         = jax.tree_util.tree_flatten(std_params)

            rng, *keys = jax.random.split(rng, config["CEM_POP"]+1)
            keys = jnp.stack(keys)
            nn_params_sample_fn = lambda key: [m + s * jax.random.normal(key, m.shape)
                                      for m, s in zip(flat_mean, flat_std)]
            pop_flat = jax.vmap(nn_params_sample_fn)(keys)
            pop_params = jax.vmap(lambda p: jax.tree_util.tree_unflatten(tree_def, p))(pop_flat)

            # rollout trajectory
            def rollout_scan(_params, _rng):
                # single params and seed
                def step_fn(carry, unused):
                    last_obs, state, rng_loc = carry
                    rng_loc, akey, skey = jax.random.split(rng_loc, 3)
                    pi, value = train_state.apply_fn(_params, last_obs)
                    action = pi.sample(seed=akey)
                    log_prob = pi.log_prob(action)
                    obsv, state_next, reward, done, info = env.step(skey, state, action, env_params)
                    transition = Transition(
                        done, action, value, reward, log_prob, last_obs, info, done
                    )
                    runner_state = (obsv, state_next, rng_loc)
                    return runner_state, transition

                obsv, env_state = env.reset(_rng, env_params)
                runner_state, traj_batch = jax.lax.scan(step_fn, (obsv, env_state, _rng), None, config["NUM_STEPS"])

                return runner_state, traj_batch

            rng, *rngs = jax.random.split(rng, config["CEM_POP"]+1)
            rngs = jnp.stack(rngs)
            _, traj_batch = jax.vmap(rollout_scan, out_axes=(0, 1))(pop_params, rngs)

            # COMPUTE TRAJ PENALTY/REWARD
            penalty = jnp.where(jnp.max(jnp.abs(traj_batch.action), axis=-1)>args.u_max, args.u_penalty, 0.0)
            new_reward = traj_batch.reward + penalty
            traj_batch = traj_batch._replace(reward=new_reward)

            # TODO adding STL robustness
            score = jax.vmap(jax_stl.jitted_call, in_axes=(1, None, None))(traj_batch.obs[:, :, :STL_N_OBS], False, 100)[:, 0]
            stl_reward = score * args.stl_reward
            new_reward = traj_batch.reward.at[-1].set(stl_reward+traj_batch.reward[-1])
            traj_batch = traj_batch._replace(reward=new_reward)

            stl_rate = jnp.mean(score>0)

            new_info = traj_batch.info
            new_info["returned_episode_returns"] = compute_episodic_return(reward=traj_batch.reward, done=traj_batch.done)
            traj_batch = traj_batch._replace(info=new_info)

            returns = jnp.sum(traj_batch.reward, axis=0)

            # Fit new Gaussian
            elite_idx = jnp.argsort(returns)[-config["CEM_ELITE"]:]
            new_mean = jax.tree_util.tree_unflatten(tree_def, [jnp.mean(s[elite_idx],0) for s in pop_flat])
            new_std  = jax.tree_util.tree_unflatten(tree_def, [jnp.std(s[elite_idx],0)  for s in pop_flat])
            # Update train state
            train_state = train_state.replace(params=new_mean)
            train_state = train_state.replace(step=train_state.step+1)

            def _print():
                jax.debug.print("CEM Training [{}/{}] Rewards: {} STL rate: {}", for_idx, int(config["NUM_UPDATES"]), jnp.mean(returns), stl_rate)
                return 0
            jax.lax.cond(freq_triggered_jax(for_idx, config["TRAIN_PRINT_FREQ"], config["NUM_UPDATES"]), _print, lambda: 0)

            metric = traj_batch.info
            metric["stl_rate"] = stl_rate
            metric["cem_return"] = returns
            if args.debug or args.freq_viz:
                metric["state"] = traj_batch.obs
                metric["action"] = traj_batch.action
                metric["reward"] = traj_batch.reward
            runner_state = train_state, new_mean, new_std, env_state, last_obs, rng
            return (for_idx+1, runner_state), metric


        def _update_step(runner_state_aug, unused):
            for_idx, runner_state = runner_state_aug
            # INIT SETUP
            if USE_RNN:
                initial_hstate = ScannedRNN.initialize_carry(config["NUM_ENVS"], config["RNN_HIDDEN_DIM"])
                runner_state = tuple(list(runner_state[:-2]) + [initial_hstate, runner_state[-1]])

            if args.env=="ant":
                if USE_RNN:
                    tmp_train_state, tmp_env_state, tmp_obs, _, _, tmp_rng = runner_state
                elif args.method!="ours":
                    tmp_train_state, tmp_env_state, tmp_obs, tmp_rng = runner_state

            if args.method=="ours":
                if args.keep_top_tvars:
                    tmp_train_state, tmp_env_state, tmp_obs, tmp_rng, tmp_last_tvars, tmp_last_tvars_val = runner_state
                else:
                    tmp_train_state, tmp_env_state, tmp_obs, tmp_rng = runner_state

                if args.env=="ant":
                    tmp_obs, tmp_env_state = reset_env_obs_state(env, env_params, tmp_rng, config["NUM_ENVS"])

                curr_tvars = tmp_obs[:, env_params.n_dim-env_params.n_tvar:env_params.n_dim]
                if args.bayesian:
                    mcmc_tvars, _, tvars_infos = get_tvars_pure(tmp_train_state, tmp_obs, tmp_rng, env_params, args,
                                                    config["NUM_ENVS"], for_idx, int(config["NUM_UPDATES"]), normalize_wrapper)
                    curr_tvars = mcmc_tvars
                if args.keep_top_tvars:  # replace curr tvars with top_tvars from previous round
                    top_indices = jnp.argsort(tmp_last_tvars_val)[-args.n_top_tvars:]
                    top_tvars = tmp_last_tvars[top_indices]
                    curr_tvars = curr_tvars.at[:args.n_top_tvars].set(top_tvars)
                    if args.bayesian:
                        tvars_infos["top_tvars"] = top_tvars

                if args.env=="ant":
                    if args.bayesian or args.keep_top_tvars:
                        runner_state = update_env_state_ant(runner_state[0], tmp_env_state, tmp_obs, runner_state[3], env_params, curr_tvars)
                    else:
                        runner_state = update_env_state_ant_no_tvars(runner_state[0], tmp_env_state, tmp_obs, runner_state[3], env_params)
                else:
                    if args.bayesian or args.keep_top_tvars:
                        runner_state = update_env_state(runner_state[0], tmp_env_state, tmp_obs, runner_state[3], env_params, curr_tvars)
            else:
                if args.env=="ant":
                    tmp_obs, tmp_env_state = reset_env_obs_state(env, env_params, tmp_rng, config["NUM_ENVS"])
                    if USE_RNN:
                        tmp_runner_state = update_env_state_ant_no_tvars(runner_state[0], tmp_env_state, tmp_obs, runner_state[-1], env_params)
                        runner_state = (runner_state[0], tmp_runner_state[1], tmp_runner_state[2], runner_state[3], runner_state[4], runner_state[5])
                    else:
                        runner_state = update_env_state_ant_no_tvars(runner_state[0], tmp_env_state, tmp_obs, runner_state[3], env_params)

            # COLLECT TRAJECTORIES
            runner_state, traj_batch = jax.lax.scan(
                make_env_step_pure(env, env_params, config["NUM_ENVS"], normalize_wrapper), runner_state, None, config["NUM_STEPS"]
            )
            penalty = jnp.where(jnp.max(jnp.abs(traj_batch.action), axis=-1)>args.u_max, args.u_penalty, 0.0)
            new_reward = traj_batch.reward + penalty
            traj_batch = traj_batch._replace(reward=new_reward)

            score = jax.vmap(jax_stl.jitted_call, in_axes=(1, None, None))(traj_batch.obs[:, :, :STL_N_OBS], False, 100)[:, 0]
            stl_reward = score * args.stl_reward
            new_reward = traj_batch.reward.at[-1].set(stl_reward+traj_batch.reward[-1])
            traj_batch = traj_batch._replace(reward=new_reward)

            stl_rate = jnp.mean(score>0)

            new_info = traj_batch.info
            new_info["returned_episode_returns"] = compute_episodic_return(reward=traj_batch.reward, done=traj_batch.done)
            traj_batch = traj_batch._replace(info=new_info)

            if args.keep_top_tvars:
                new_last_tvars = curr_tvars
                if args.rank_tvars_by=="score":
                    new_last_tvars_val = score
                elif args.rank_tvars_by=="end_reward":
                    new_last_tvars_val = traj_batch.reward[-1]
                elif args.rank_tvars_by=="sum_reward":
                    new_last_tvars_val = jnp.sum(traj_batch.reward, axis=0)
                elif args.rank_tvars_by=="critic":
                    new_last_tvars_val = traj_batch.value[0]
                else:
                    raise NotImplementedError

                if args.fuse_tvars:
                    # Previously have (shape (N, k), (N, )): `tmp_last_tvars`, `tmp_last_tvars_val`
                    # Currently we have: `new_last_tvars`, `new_last_tvars_val`
                    # Merge to get `fused_last_tvars` and `fused_last_tvars_val` with the top-N tvars_val
                    combined_tvars = jnp.concatenate([tmp_last_tvars, new_last_tvars], axis=0)
                    combined_vals = jnp.concatenate([tmp_last_tvars_val, new_last_tvars_val], axis=0)
                    top_n_vals, top_n_indices = jax.lax.top_k(combined_vals, k=args.num_envs)
                    top_n_tvars = combined_tvars[top_n_indices]
                    new_last_tvars = top_n_tvars
                    new_last_tvars_val = top_n_vals

            # RNN #  train_state, env_state, obsv, done, hstate, rng
            if USE_RNN:
                train_state, env_state, last_obs, last_done, hstate, rng = runner_state
                ac_in = (normalize_wrapper(last_obs[np.newaxis, :]), last_done[np.newaxis, :])
                _, _, last_val = train_state.apply_fn(train_state.params, hstate, ac_in)
                last_val = last_val.squeeze(0)
            else:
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
                    if USE_RNN:
                        init_hstate, traj_batch, advantages, targets = batch_info
                    else:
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

                    def _loss_fn_rnn(params, init_hstate, traj_batch, gae, targets):
                        # RERUN NETWORK
                        _, pi, value = train_state.apply_fn(params, init_hstate[0], (normalize_wrapper(traj_batch.obs), traj_batch.last_done))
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
                        loss_actor2 = jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * gae
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        total_loss = loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy

                        return total_loss, (value_loss, loss_actor, entropy)

                    if USE_RNN:
                        grad_fn = jax.value_and_grad(_loss_fn_rnn, has_aux=True)
                        total_loss, grads = grad_fn(
                            train_state.params, init_hstate, traj_batch, advantages, targets
                        )
                    else:
                        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                        total_loss, grads = grad_fn(
                            train_state.params, traj_batch, advantages, targets
                        )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                if USE_RNN:
                    train_state, init_hstate, traj_batch, advantages, targets, rng = update_state
                else:
                    train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert (
                    batch_size == config["NUM_STEPS"] * config["NUM_ENVS"]
                ), "batch size must be equal to number of steps * number of envs"
                if USE_RNN:
                    permutation = jax.random.permutation(_rng, config["NUM_ENVS"])
                    batch = (init_hstate, traj_batch, advantages, targets)
                    shuffled_batch = jax.tree_util.tree_map(
                        lambda x: jnp.take(x, permutation, axis=1), batch
                    )

                    minibatches = jax.tree_util.tree_map(
                        lambda x: jnp.swapaxes(
                            jnp.reshape(x, [x.shape[0], config["NUM_MINIBATCHES"], -1] + list(x.shape[2:])), 1, 0,
                        ),
                        shuffled_batch,
                    )

                    train_state, total_loss = jax.lax.scan(
                        _update_minibatch, train_state, minibatches
                    )
                    update_state = (train_state, init_hstate, traj_batch, advantages, targets, rng)

                else:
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

            if USE_RNN:
                init_hstate = initial_hstate[None, :]
                update_state = (train_state, init_hstate, traj_batch, advantages, targets, rng)
            else:
                update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            metric = traj_batch.info
            rng = update_state[-1]

            metric["stl_rate"] = stl_rate
            if args.debug or args.freq_viz:
                metric["state"] = traj_batch.obs
                metric["action"] = traj_batch.action
                metric["reward"] = traj_batch.reward

            def _print():
                jax.debug.print("PPO Training [{}/{}] r:{} score:{} STL rate: {}",
                        for_idx, int(config["NUM_UPDATES"]),
                        jnp.mean(traj_batch.reward), jnp.mean(score), jnp.mean(stl_rate))
                return 0
            jax.lax.cond(freq_triggered_jax(for_idx, config["TRAIN_PRINT_FREQ"], config["NUM_UPDATES"]), _print, lambda: 0)
            if USE_RNN:
                runner_state = (train_state, env_state, last_obs, last_done, hstate, rng)
            else:
                if args.keep_top_tvars:
                    runner_state = (train_state, env_state, last_obs, rng, new_last_tvars, new_last_tvars_val)
                else:
                    runner_state = (train_state, env_state, last_obs, rng)
            for_idx+=1
            return (for_idx, runner_state), metric

        if USE_GRAD:
            runner_state_aug = (start_step_idx, (train_state, env_state, last_obs, rng))
            (_, final_runner_state), metric = jax.lax.scan(
                _update_step_grad, runner_state_aug, None, num_updates_per_chunk)
        elif USE_CEM:
            runner_state_aug = (start_step_idx, (train_state, mean_params, std_params, env_state, last_obs, rng))
            (_, final_runner_state), metric = jax.lax.scan(
                _update_step_cem, runner_state_aug, None, num_updates_per_chunk)

        else:
            if USE_RNN:
                init_hstate = ScannedRNN.initialize_carry(config["NUM_ENVS"], config["RNN_HIDDEN_DIM"])
                runner_state_aug = (start_step_idx, (train_state, env_state, last_obs, jnp.zeros((config["NUM_ENVS"]), dtype=bool), init_hstate, rng))
            else:
                if args.keep_top_tvars:
                    runner_state_aug = (start_step_idx, (train_state, env_state, last_obs, rng, last_tvars, last_tvars_val))
                else:
                    runner_state_aug = (start_step_idx, (train_state, env_state, last_obs, rng))
            (_, final_runner_state), metric = jax.lax.scan(
                _update_step, runner_state_aug, None, num_updates_per_chunk)

        return final_runner_state, metric

    return train_step_fn

def compute_robustness_acc(jax_stl: jstl.JaxSTLFormula, trace: chex.Array, hard=True, tau=100):  # (N, T, k)
    score = jax.vmap(jax_stl.jitted_call, in_axes=(0, None, None), out_axes=0)(trace, hard, tau)
    stl_acc = jnp.mean(score[:, 0]>0)
    return score, stl_acc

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

def compute_discounted_returns(rewards: jnp.ndarray, gamma: float) -> jnp.ndarray:
    # Transpose rewards to (T, N) to scan over the time dimension.
    rewards_t = rewards.T
    def scan_fn(carry_return, reward_t):
        # The return at this step is the current reward + discounted future return.
        current_return = reward_t + gamma * carry_return
        return current_return, current_return

    _, returns_t = jax.lax.scan(scan_fn, jnp.zeros(rewards.shape[0]), rewards_t, reverse=True)
    return returns_t.T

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


def create_nn_and_optimizer(env, env_params, config, rng):
    def ad_linear_schedule2(count):
        progress = (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        # progress 0->1
        lr_init = config["LR"]
        lr_end = config["LR"] * args.lr_decay_factor
        lr_start_decay = 0.0
        alpha = (jnp.clip(progress, lr_start_decay, 1.0) - lr_start_decay) / (1 - lr_start_decay)
        scheduled_lr = lr_init * (1-alpha) + lr_end * alpha
        return scheduled_lr

    network = choose_actor_critic(env, env_params, config)
    rng, _rng = jax.random.split(rng)

    if args.method=="rnn":
        init_x = (jnp.zeros((1, config["NUM_ENVS"], env.obs_dim)), jnp.zeros((1, config["NUM_ENVS"])))
        init_hstate = ScannedRNN.initialize_carry(config["NUM_ENVS"], config["RNN_HIDDEN_DIM"])
        network_params = network.init(_rng, init_hstate, init_x)
    else:
        init_x = jnp.zeros(env.obs_dim)
        network_params = network.init(_rng, init_x)

    tx = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(learning_rate=ad_linear_schedule2),
    )

    train_state = TrainState.create(
        apply_fn=network.apply,
        params=network_params,
        tx=tx,
    )

    return train_state, rng

def reset_env_obs_state(env, env_params, rng, n_envs):
    reset_rng = jax.random.split(rng, n_envs)
    obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(reset_rng, env_params)
    return obsv, env_state

def rollout_and_eval_stl(train_state, env_state, obsv, rng, env_params, tvars, n_trajs, env, normalize_wrapper, jax_stl, get_last=False):
    if tvars is None:
        if args.method=="rnn":
            dup_last_done = jnp.zeros((n_trajs,), dtype=bool)
            dup_hstate = ScannedRNN.initialize_carry(n_trajs, args.rnn_hidden_dim)
            runner_state = (train_state, env_state, obsv, dup_last_done, dup_hstate, rng)
        else:
            runner_state = (train_state, env_state, obsv, rng)
    else:
        if args.env=="ant":
            runner_state = update_env_state_ant(train_state, env_state, obsv, rng, env_params, tvars)
        else:
            runner_state = update_env_state(train_state, env_state, obsv, rng, env_params, tvars)
    if get_last:
        if args.env=="ant":
            runner_state, traj_batch = jax.lax.scan(
                make_env_step_pure_last(env, env_params, n_trajs, normalize_wrapper), runner_state, None, env_params.nt)
        elif args.env=="unicycle":
            runner_state, traj_batch = jax.lax.scan(
                make_env_step_pure_last_unicycle(env, env_params, n_trajs, normalize_wrapper), runner_state, None, env_params.nt)
        else:
            raise NotImplementedError
    else:
        runner_state, traj_batch = jax.lax.scan(
            make_env_step_pure(env, env_params, n_trajs, normalize_wrapper), runner_state, None, env_params.nt)
    trace = jnp.swapaxes(traj_batch.obs, 0, 1)[:, :env_params.nt]  # (N, T, K)
    robustness_score, stl_acc = compute_robustness_acc(jax_stl, trace, hard=True)
    return runner_state, traj_batch, trace, robustness_score, stl_acc

def print_stl_metric_line(rob_score, keyword="Testing"):
    assert len(rob_score.shape)==1
    stl_acc = jnp.mean(rob_score>0)
    print("### %s  STL: %.4f   Robustness_score:   min:%.5f   max:%.5f   mean:%.5f   std:%.5f"%(
        keyword, stl_acc, jnp.min(rob_score), jnp.max(rob_score), jnp.mean(rob_score), jnp.std(rob_score)))

def freq_triggered(iter_i, freq, n_total, last_true=True):
    return iter_i % freq == 0 or (last_true and iter_i == n_total - 1)

def freq_triggered_jax(iter_i, freq, n_total):
    return jnp.logical_or(iter_i % freq == 0, iter_i == n_total - 1)

def jax_to_numpy(pytree):
  return jax.tree_util.tree_map(
      lambda x: np.asarray(x) if isinstance(x, jnp.ndarray) else x,
      pytree
  )

def hex_to_rgba(hex_color_string, alpha=1.0):
    if hex_color_string.startswith("#"):
        hex_color_string = hex_color_string[1:]
    r = int(hex_color_string[0:2], 16) / 255.0
    g = int(hex_color_string[2:4], 16) / 255.0
    b = int(hex_color_string[4:6], 16) / 255.0
    return (r, g, b, alpha)

def main():
    utils.setup_exp_and_logger(args, test=args.test, dryrun=args.viz_only)
    t_main_func_start=time.perf_counter()

    env_params, jax_stl, ap_vals_func = generate_scene(args=args)
    config = {
        "LR": args.lr,
        "NUM_ENVS": args.num_envs,
        "NUM_STEPS": env_params.nt,
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "UPDATE_EPOCHS": args.update_epochs,
        "NUM_MINIBATCHES": args.num_minibatches,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "CLIP_EPS": 0.2,
        "ENT_COEF": args.ent_coeff,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": args.activation,
        "NORMALIZE_ENV": True,
        "T_MAX": env_params.nt,
        "N_CHUNKS": args.n_chunks,
        "RNN_HIDDEN_DIM": args.rnn_hidden_dim,
        "CEM_POP": args.cem_pop,
        "CEM_ELITE": args.cem_elite,
        "CEM_INIT_STD": args.cem_init_std,
    }
    if args.method=="cem":
        config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    elif args.method=="grad":
        config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    else:
        config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
        config["MINIBATCH_SIZE"] = config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]

    config["TRAIN_PRINT_FREQ"] = max(1, config["NUM_UPDATES"]//10) if args.train_print_freq is None else args.train_print_freq

    if args.env == "panda":
        visualize_func = scene_utils.visualize_panda
    elif args.env == "drone":
        visualize_func = scene_utils.visualize_drone
    elif args.env == "ant":
        visualize_func = scene_utils.visualize_simple
    else:
        visualize_func = scene_utils.visualize_simple

    visualize_func(None, None, env_params, "%s/scene_layout.png"%(args.viz_dir), n_rows=1, n_cols=1)

    if args.viz_only:
        visualize_func(None, None, env_params, "viz/scene_layout.png", n_rows=1, n_cols=1, show=True)
        return

    print(args.exp_dir_full)

    res_d = {}
    res_d["meta"] = {
        "args":args, "env":args.env, "method":args.method, "stl_type":args.stl_type, "exp_dir_full":args.exp_dir_full
    }
    res_d["times"] = {}
    if args.dummy_res:
        res_d["stl_rate"] = [np.random.uniform(0.8, 1.0) for _ in range(50)]
        res_d["stl_acc_0"] = np.random.uniform(0.8, 1.0)
        res_d["stl_acc_sim"] = np.random.uniform(0.8, 1.0)
        res_d["times"]["train"] = 50 * np.random.uniform(0.8, 1.0)
        find_key_list=[
                "stl_acc_bayesian_one",
                "stl_acc_bayesian_critic",
                "stl_acc_bayesian_sim",
                "stl_acc_topk_tvar_critic",
                "stl_acc_topk_tvar_sim",
                "stl_acc_samp_critic",
                "stl_acc_sim",
                ]
        for key in find_key_list:
            res_d[key] = np.random.uniform(0.8, 1.0)
        np.savez("%s/results.npz"%(args.exp_dir_full),data=res_d)
        return

    t_train_list = []
    t_train_start = time.perf_counter()
    args.n_tvar = env_params.n_tvar
    TVAR_END_IDX = TVAR_START_IDX + env_params.n_tvar
    FLAG_START_IDX = TVAR_END_IDX + 5

    if args.method=="ours":
        def normalize_wrapper(x):
            if args.env=="drone" and args.agile:
                return jnp.concatenate([
                    x[..., 0:3] / 5.0,
                    x[..., 3:6] / args.drone_vmax,
                    x[..., 6:9] / jnp.pi,
                    x[..., 9:12] / args.drone_wmax,
                    x[..., N_DIM:TVAR_END_IDX+1]/args.nt,
                    x[..., TVAR_END_IDX+1:],
                ], axis=-1)
            else:
                if args.state_x:
                    return jnp.concatenate([
                        x[..., 0:N_DIM],
                        x[..., N_DIM:TVAR_END_IDX] / args.nt,
                        x[..., TVAR_END_IDX:TVAR_END_IDX+1] * 0.0,
                        x[..., TVAR_END_IDX+1:] * 0.0,
                    ], axis=-1)
                elif args.state_xt:
                    return jnp.concatenate([
                        x[..., 0:N_DIM],
                        x[..., N_DIM:TVAR_END_IDX] / args.nt,
                        x[..., TVAR_END_IDX:TVAR_END_IDX+1] / args.nt,
                        x[..., TVAR_END_IDX+1:] * 0.0,
                    ], axis=-1)
                elif args.state_xtprog:
                    return jnp.concatenate([
                        x[..., 0:N_DIM],
                        x[..., N_DIM:TVAR_END_IDX] / args.nt,
                        x[..., TVAR_END_IDX:TVAR_END_IDX+1]/args.nt,
                        x[..., TVAR_END_IDX+1:TVAR_END_IDX+1+4],
                        x[..., TVAR_END_IDX+1+4:] * 0.0,
                    ], axis=-1)
                elif args.state_xtprogflag:
                    return jnp.concatenate([
                        x[..., 0:N_DIM],
                        x[..., N_DIM:TVAR_END_IDX] / args.nt,
                        x[..., TVAR_END_IDX:TVAR_END_IDX+1]/args.nt,
                        x[..., TVAR_END_IDX+1:TVAR_END_IDX+1+4+env_params.n_reach],
                        x[..., TVAR_END_IDX+1+4+env_params.n_reach:] * 0.0,
                    ], axis=-1)
                else:
                    return jnp.concatenate([
                        x[..., 0:N_DIM],
                        x[..., N_DIM:TVAR_END_IDX+1]/args.nt,
                        x[..., TVAR_END_IDX+1:],
                    ], axis=-1)
    elif args.method=="tau-mdp":
        def normalize_wrapper(x):
            return jnp.concatenate([
                x[..., :-1],
                x[..., -1:]/args.nt,
            ], axis=-1)
    elif args.method == "f-mdp":
        def normalize_wrapper(x):
            return jnp.concatenate([
                x[..., 0:N_DIM+env_params.n_Fs+env_params.n_Gs],
                x[..., N_DIM+env_params.n_Fs+env_params.n_Gs:N_DIM+env_params.n_Fs+env_params.n_Gs+1]/args.nt,
            ], axis=-1)
    elif args.method in ["rnn", "cem", "grad"]:
        def normalize_wrapper(x):
            return x
    else:
        raise NotImplementedError

    if args.env == "ant":
        def low_normalize_wrapper(x):
            return jnp.concatenate([
                x[..., 2:29],
                x[..., 29:31] - x[..., 0:2]
            ], axis=-1)

    aug_reset_fn, aug_trans_fn, aug_reward_fn = make_aug_functions(env_params, ap_vals_func)

    # generate the random seed
    rng = jax.random.PRNGKey(args.seed)

    # generate the env
    if args.env == "ant":
        track_nn = ActorCritic(low_M_DIM, hiddens=args.low_hiddens, activation=config["ACTIVATION"], is_discrete=False)
        low_init_x = jnp.zeros(N_DIM + 2) # for goal_xy
        track_nn_params = track_nn.init(rng, low_normalize_wrapper(low_init_x))
        low_train_state = TrainState.create(
            apply_fn=track_nn.apply,
            params=track_nn_params,
            tx=optax.adam(learning_rate=1e-9, eps=1e-5),
        )

        low_train_state = checkpoints.restore_checkpoint(
            ckpt_dir=utils.jax_smart_path(args.track_nn_pretrained_path),
            target=low_train_state,
        )

        env = TimeAnt(extra_scene=env_params)
        env = MyBraxGymnaxWrapper(env,
                episode_length=1000,
                action_repeat=1,
                low_train_state=low_train_state,
                low_normalize_wrapper=low_normalize_wrapper)

    else:
        env = MyEnv()
    env = add_env_wrappers(env, env_params, aug_reset_fn, aug_trans_fn, aug_reward_fn)

    train_state, rng = create_nn_and_optimizer(env, env_params, config, rng)

    # load pretrained model
    loaded_tvars, loaded_tvars_val = None, None
    if args.net_pretrained_path is not None:
        train_state = checkpoints.restore_checkpoint(
            ckpt_dir=utils.jax_smart_path(args.net_pretrained_path),
            target=train_state,
        )
        if args.keep_top_tvars:
            pretrain_exp_name = utils.smart_npy_path(args.net_pretrained_path)
            pret_data = np.load(pretrain_exp_name, allow_pickle=True)['data'].item()
            loaded_tvars = pret_data["last_tvars"]
            loaded_tvars_val = pret_data["last_tvars_val"]

    # initialize carry
    rng, _rng = jax.random.split(rng)
    obsv, env_state = reset_env_obs_state(env, env_params, _rng, config["NUM_ENVS"])

    if args.method=="cem":
        mean_params = train_state.params
        std_params  = jax.tree_util.tree_map(lambda x: jnp.full_like(x, config["CEM_INIT_STD"]), mean_params)
        carry = [train_state, mean_params, std_params, env_state, obsv, rng]
    else:
        if args.keep_top_tvars:
            prev_tvars = obsv[:, N_DIM:TVAR_END_IDX] if loaded_tvars is None else loaded_tvars
            prev_tvars_val = prev_tvars[:, 0] * 0.0 + (-1000000) if loaded_tvars_val is None else loaded_tvars_val
            carry = [train_state, env_state, obsv, rng, prev_tvars, prev_tvars_val]
        else:
            carry = [train_state, env_state, obsv, rng]

    if args.n_chunks>0:
        ######################################
        ###  MAIN TRAINING LOOP (JIT MODE) ###
        t_train_make_start = time.perf_counter()
        train_func_raw = make_ppo(env, env_params, config, jax_stl, normalize_wrapper)
        if args.no_jit:
            train_func = train_func_raw
        else:
            train_func = jax.jit(train_func_raw, static_argnames=["num_updates_per_chunk"])
        all_metrics = []
        to_delete_keys = ['obs_st', 'returned_episode_lengths', 'returned_episode']
        t_train_make_end = time.perf_counter()
        t_train_make = t_train_make_end - t_train_make_start
        t_train_list.append(t_train_make)
        for chunk_i in range(args.n_chunks):
            #################
            # PPO training  #
            t_train_chunk_start = time.perf_counter()
            carry, metrics_chunk = train_func(carry, config["NUM_UPDATES"] // args.n_chunks)
            jax.block_until_ready(metrics_chunk)
            t_train_chunk_end = time.perf_counter()
            t_train_list.append(t_train_chunk_end - t_train_chunk_start)

            all_metrics.append(metrics_chunk)
            if args.method=="rnn":
                carry = (carry[0], carry[1], carry[2], carry[-1])

            #################
            #  save model   #
            if freq_triggered(chunk_i, args.save_freq, args.n_chunks):
                checkpoints.save_checkpoint(
                    ckpt_dir=os.path.abspath(args.model_dir),  # The directory to save in
                    target=carry[0],          # The object to save (your train_state)
                    step=0,                   # The current training step or epoch
                    prefix='ckpt_last',       # A prefix for the checkpoint file name
                    keep=1,                   # How many models to keep
                    overwrite=True,           # Overwrites the last saved checkpoint of the same step
                )

            #################
            # do evaluation #
            if args.freq_viz and freq_triggered(chunk_i, args.viz_freq, args.n_chunks):
                if args.env == "ant":
                    tmp_states = metrics_chunk['state'][0, :] # T, N, 29
                    tmp_waypoints = metrics_chunk['goal_xy'][0, :]
                    tmp_waypoints = None
                    visualize_func(metrics_chunk['state'][0, :], None, env_params, "%s/viz_%d_dense.png"%(args.viz_dir, chunk_i), n_rows=5, n_cols=5,
                                   waypoints=tmp_waypoints)

                    if args.gen_gif:
                        trajs_rollout = [xxx for xxx in tmp_states[:, 0, :31]]
                        render_sys = mjcf.loads(env._env._env._env.xml_str)

                        cam = mujoco.MjvCamera()
                        mujoco.mjv_defaultFreeCamera(render_sys.mj_model, cam)
                        cam.lookat = np.array([0.0, 0.0, 0.0])
                        cam.distance = 30.0
                        cam.elevation = -45

                        image_bytes = scene_utils.render_ant(render_sys.tree_replace({'opt.timestep': 0.1}), trajs_rollout, camera=cam)
                        with open("%s/sim_%03d.gif"%(args.viz_dir, chunk_i), 'wb') as f:
                            f.write(image_bytes)

                else:
                    visualize_func(metrics_chunk['state'][0, :], None, env_params, "%s/viz_%d_dense.png"%(args.viz_dir, chunk_i), n_rows=5, n_cols=5)

            if args.debug or args.freq_viz:
                del all_metrics[-1]["state"]
                del all_metrics[-1]["action"]
                del all_metrics[-1]["reward"]
                if args.env == "ant":
                    del all_metrics[-1]["goal_xy"]

            for del_key in to_delete_keys:
                if del_key in all_metrics[-1]:
                    del all_metrics[-1][del_key]

        metrics = jax.tree_util.tree_map(stack_or_concatenate, *all_metrics)
        for key in metrics:
            if hasattr(metrics[key], "shape"):
                print(key, metrics[key].shape)
            else:
                if hasattr(metrics[key], "keys"):
                    for subkey in metrics[key].keys():
                        if hasattr(metrics[key][subkey], "shape"):
                            print(key, subkey, metrics[key][subkey].shape)

        if args.method=="rnn":
            train_state, _, _, _rng = carry
        elif args.method=="cem":
            train_state, mean_params, std_params, _, _, rng = carry
            train_state = TrainState.create(
                apply_fn=train_state.apply_fn,
                params=mean_params,
                tx=train_state.tx,
            )
        else:
            if args.keep_top_tvars:
                train_state, _, _, _rng, _, _ = carry
            else:
                train_state, _, _, _rng = carry

        t_train_end=time.perf_counter()
        res_d["times"]["train"] = t_train_end - t_train_start
        res_d["times"]["train_list"] = t_train_list

        # ANALYSIS & VISUALIZATION
        stl_rates = metrics["stl_rate"]
        scene_utils.plot_curve(stl_rates, "Updates", "STL rate", "%s/rl_stl_rate.png"%(args.viz_dir))
        stl_sat_first_at = jnp.argwhere(stl_rates>0, size=(1), fill_value=-1).item()
        print("#"*64)
        print("### Training STL: final: %.4f   average: %.4f   best: %.4f @%d   first: @%d"%(
            stl_rates[-1], jnp.mean(stl_rates), jnp.max(stl_rates), jnp.argmax(stl_rates), stl_sat_first_at
        ))

        out_array = metrics["returned_episode_returns"]
        scene_utils.plot_curve(out_array.mean(-1).reshape(-1), "Updates", "Return", "%s/rl_dense_return_iter.png"%(args.viz_dir))
        scene_utils.plot_curve(out_array.mean(-1)[:,0], "Updates", "Return (episode)", "%s/rl_episodic_return0_iter.png"%(args.viz_dir))
        scene_utils.plot_curve(out_array.mean(-1)[:,-1], "Updates", "Return (episode)", "%s/rl_episodic_return1_iter.png"%(args.viz_dir))

        res_d["stl_rate"] = stl_rates
        res_d["epi_ret_mean"] = jnp.mean(metrics["returned_episode_returns"], axis=-1)
        res_d["epi_ret_std"] = jnp.std(metrics["returned_episode_returns"], axis=-1)

    #######################################################################################
    ######################################### TEST ########################################
    #######################################################################################
    test_rng = jax.random.PRNGKey(args.test_seed)
    obsv, env_state = reset_env_obs_state(env, env_params, test_rng, args.n_test_env)

    def make_repeat(n_dup):
        def repeat_leaf(x):
            return jnp.repeat(x, n_dup, axis=0)
        return repeat_leaf

    n_tries = args.n_test_tries
    repeat_N_func = make_repeat(n_tries)
    dup_obsv = jax.tree_util.tree_map(repeat_N_func, obsv)
    dup_env_state = jax.tree_util.tree_map(repeat_N_func, env_state)

    TOPK=1
    n_test = args.n_test_env
    n_dim = env_params.n_dim
    n_tvar = env_params.n_tvar
    repeat_K_func = make_repeat(TOPK)
    row_indices = jnp.arange(n_test)

    def new_rollout_and_eval_stl(_env_state, _obsv, _rng, _tvars, _n_runs, get_last=False):
        return rollout_and_eval_stl(train_state, _env_state, _obsv, _rng, env_params, _tvars, _n_runs, env, normalize_wrapper, jax_stl, get_last)

    # Different test modes (baseline only has normal - but can sample n_tries times)
    # 0-normal; 1-bay-one; 2-bay-critic; 3-bay-sim; 4-samp-critic; 5-samp-sim; 6-tvars-critic; 7-tvars-sim

    ### plot figure
    if args.test_plot:
        new_runner_state, traj_batch, trace, rob_score, stl_acc = \
            new_rollout_and_eval_stl(env_state, obsv, test_rng, None, n_test)

        print("STL success rate:%.4f (%d tests)"%(np.mean(rob_score[:,0]>0), n_test))

        _trajs = traj_batch.obs
        _tvars = _trajs[0,:,TVAR_START_IDX:TVAR_END_IDX]
        _scores = rob_score[:,0]
        _values = jnp.swapaxes(traj_batch.value, 0, 1)[:, 0].reshape(args.n_test_env)
        _rewards = jnp.swapaxes(traj_batch.reward, 0, 1)[:, :env_params.nt].reshape(args.n_test_env, env_params.nt)
        _return_val = compute_discounted_returns(_rewards, gamma=config["GAMMA"])[:, 0]

        if args.env == "linear":
            # try to pick the ones that are really "good"
            REGION_LW = 1.5
            REGION_ALPHA = 0.6
            TRAJ_LW = 2.5
            TRAJ_ALPHA = 0.8
            REGION_ALPHA *= 0.3
            MARKER_SIZE = 2
            AGENT_R = 0.16
            FONTSIZE = 18
            TRAJ_COLOR = "#0D85D8"  #  "#52bf90"  # #008080
            buffer = 0.5
            color_list = ["blue", "green", "grey", "orange", "royalblue", "purple", "brown", "salmon", "pink", "lightblue"]
            viz_cnt = 0
            for ni in range(args.n_test_env):
                if _scores[ni]<=0:
                    continue
                viz_cnt+=1
                if viz_cnt>5:
                    break
                plt.figure(figsize=(4, 4))
                ax = plt.gca()
                color_idx = 0
                for key in env_params.object_dict:
                    obj_array = env_params.object_dict[key]
                    alpha_factor = 1.0
                    if "B" in key:
                        obj_color = "#666666"
                    elif "K" in key:
                        obj_color = "#1dbc60"
                        alpha_factor = 0.25
                    elif "D" in key:
                        obj_color = "#ff0000"
                        alpha_factor = 0.25
                    elif "x" in key:
                        obj_color = "#ff7500"
                        alpha_factor = 0.25
                    else:
                        obj_color = "#6897bb"
                        alpha_factor = 0.25
                    if obj_array[1]==0:  # circle case
                        ax.add_patch(Circle(obj_array[2:4], obj_array[5], color=obj_color, alpha=1.0 * alpha_factor, linewidth=REGION_LW))
                    else:  # rectangle case
                        lower_x = obj_array[2] - obj_array[5]
                        lower_y = obj_array[3] - obj_array[6]
                        ax.add_patch(Rectangle([lower_x, lower_y], obj_array[5]*2, obj_array[6]*2, color=obj_color, alpha=1.0* alpha_factor, linewidth=REGION_LW))
                    if "B" not in key:
                        plt.text(obj_array[2]+0.25, obj_array[3]-0.12, s=key, fontsize=FONTSIZE)
                    color_idx = (color_idx + 1) % len(color_list)
                for seg_i in range(args.nt):
                    if seg_i!=args.nt-1:
                        plt.plot(_trajs[seg_i:seg_i+2,ni,0], _trajs[seg_i:seg_i+2,ni,1], color=TRAJ_COLOR,
                            linewidth=TRAJ_LW, alpha=1.0) #alpha=TRAJ_ALPHA * max(0.99, 1.0-0.9*seg_i/(args.nt-1)))
                    ax.add_patch(Circle(_trajs[seg_i,ni,0:2], AGENT_R, color=TRAJ_COLOR, alpha=1.0, linewidth=REGION_LW))

                plt.axis("scaled")
                plt.xlim(env_params.min_x[0]-buffer, env_params.max_x[0]+buffer)
                plt.ylim(env_params.min_x[1]-buffer, env_params.max_x[1]+buffer)
                ax.set_xticks([])
                ax.set_yticks([])
                plt.tight_layout()
                plt.savefig("%s/test_sim_0lin_%04d.pdf"%(args.viz_dir, ni), bbox_inches='tight', pad_inches=0.1)
                plt.close()
        elif args.env == "unicycle":
            # try to pick the ones that are really "good"
            REGION_LW = 1.5
            REGION_ALPHA = 0.6
            TRAJ_LW = 2.5
            TRAJ_ALPHA = 0.8
            REGION_ALPHA *= 0.3
            MARKER_SIZE = 2
            AGENT_R = 0.16
            FONTSIZE = 18
            TRAJ_COLOR = "#0D85D8"
            buffer = 0.5
            color_list = ["blue", "green", "grey", "orange", "royalblue", "purple", "brown", "salmon", "pink", "lightblue"]
            viz_cnt = 0
            for ni in range(args.n_test_env):
                if _scores[ni]<=0:
                    continue
                viz_cnt+=1
                if viz_cnt>20:
                    break
                plt.figure(figsize=(4, 4))
                ax = plt.gca()
                color_idx = 0
                for key in env_params.object_dict:
                    obj_array = env_params.object_dict[key]
                    alpha_factor = 1.0
                    if "x" in key:
                        obj_color = "#ff7500"
                        alpha_factor = 0.25
                    elif "B" in key or "E" in key or "G" in key:
                        obj_color = "#666666"
                    elif "K" in key and key.split("K")[1].isnumeric():
                        obj_color = "#1dbc60"
                        alpha_factor = 0.25
                    elif "D" in key and key.split("D")[1].isnumeric():
                        obj_color = "#ff0000"
                        alpha_factor = 0.25
                    else:
                        obj_color = "#6897bb"
                        alpha_factor = 0.25
                    if obj_array[1]==0:  # circle case
                        ax.add_patch(Circle(obj_array[2:4], obj_array[5], color=obj_color, alpha=1.0 * alpha_factor, linewidth=REGION_LW))
                    else:  # rectangle case
                        lower_x = obj_array[2] - obj_array[5]
                        lower_y = obj_array[3] - obj_array[6]
                        ax.add_patch(Rectangle([lower_x, lower_y], obj_array[5]*2, obj_array[6]*2, color=obj_color, alpha=1.0* alpha_factor, linewidth=REGION_LW))
                    if "B" not in key:
                        plt.text(obj_array[2]+0.25, obj_array[3]-0.12, s=key, fontsize=FONTSIZE)
                    color_idx = (color_idx + 1) % len(color_list)
                for seg_i in range(args.nt):
                    if seg_i!=args.nt-1:
                        plt.plot(_trajs[seg_i:seg_i+2,ni,0], _trajs[seg_i:seg_i+2,ni,1], color=TRAJ_COLOR,
                            linewidth=TRAJ_LW, alpha=1.0) #alpha=TRAJ_ALPHA * max(0.99, 1.0-0.9*seg_i/(args.nt-1)))

                    DX=0.25
                    DX1=0.15
                    DY=0.15
                    raw_vertices = np.array([[DX, 0], [-DX1, DY], [-DX1/2, 0], [-DX1, -DY]])
                    _theta = _trajs[seg_i, ni, 2]
                    vertices_x = raw_vertices[:, 0] * np.cos(_theta) - raw_vertices[:, 1] * np.sin(_theta) + _trajs[seg_i, ni, 0]
                    vertices_y = raw_vertices[:, 0] * np.sin(_theta) + raw_vertices[:, 1] * np.cos(_theta) + _trajs[seg_i, ni, 1]
                    new_vertices = np.stack([vertices_x, vertices_y], axis=-1)
                    ax.add_patch(Polygon(new_vertices, color=TRAJ_COLOR, alpha=1.0, linewidth=REGION_LW))

                plt.axis("scaled")
                plt.xlim(env_params.min_x[0]-buffer, env_params.max_x[0]+buffer)
                plt.ylim(env_params.min_x[1]-buffer, env_params.max_x[1]+buffer)
                ax.set_xticks([])
                ax.set_yticks([])
                plt.tight_layout()
                plt.savefig("%s/test_sim_1car_%04d.pdf"%(args.viz_dir, ni), bbox_inches='tight', pad_inches=0.1)
                plt.close()

        elif args.env=="panda":
            import pybullet as p
            import pybullet_data
            physicsClient = p.connect(p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, 0)
            planeId = p.loadURDF("plane.urdf")
            table_angle = p.getQuaternionFromEuler([0, 0, np.pi/2])

            # add scene
            table_pos = [0.15, 0, 0.65]
            tableId = p.loadURDF("table/table.urdf", table_pos, table_angle, useFixedBase=1)
            table_z = p.getVisualShapeData(tableId)[0][5][2]
            print(table_z)
            bias = 0.15
            table_surface_z = table_pos[2] + table_z + bias
            color_idx = 0
            color_list = ["#bb0000", "#00bb00", "#0000bb"]

            for key in env_params.object_dict:
                obj_array = env_params.object_dict[key]
                alpha_factor = 1.0
                if "x" in key:
                    continue
                elif "A" in key and key.split("A")[1].isnumeric():
                    obj_color = color_list[color_idx]
                    color_idx = (color_idx + 1) % len(color_list)
                elif "W" in key:
                    continue
                elif "B" in key or "E" in key or "G" in key:
                    obj_color = "#666666"
                elif "K" in key and key.split("K")[1].isnumeric():
                    obj_color = "#1dbc60"
                    alpha_factor = 0.25
                elif "D" in key and key.split("D")[1].isnumeric():
                    obj_color = "#ff0000"
                    alpha_factor = 0.25
                else:
                    obj_color = "#6897bb"
                    alpha_factor = 0.25

                if obj_array[1]==2:  # circle case
                    sphere_visual_shape = p.createVisualShape(p.GEOM_SPHERE, radius=obj_array[5], rgbaColor=hex_to_rgba(obj_color))  # [0, 1, 0, 1]
                    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=sphere_visual_shape,
                                      basePosition=[obj_array[2], obj_array[3], obj_array[4] + table_surface_z])
                elif obj_array[1]==3:  # cube case
                    lower_x = obj_array[2] - obj_array[5]
                    lower_y = obj_array[3] - obj_array[6]
                    cube_visual_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[obj_array[5], obj_array[6], obj_array[7]], rgbaColor=hex_to_rgba(obj_color)) # [1, 0, 0, 1])
                    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=cube_visual_shape,
                                      basePosition=[obj_array[2], obj_array[3], obj_array[4] + table_surface_z])
                elif obj_array[1]==0: # disk->cylinder
                    cylinder_visual_shape = p.createVisualShape(p.GEOM_CYLINDER, radius=obj_array[5], length=obj_array[7], rgbaColor=hex_to_rgba(obj_color))
                    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=cylinder_visual_shape,
                                      basePosition=[obj_array[2], obj_array[3], obj_array[4] + table_surface_z])
                else:
                    print("Unrecognized obj_type=",obj_array[1],"for key",key)
                    raise NotImplementedError

            # add robot
            startPos = [0, 0, table_surface_z] # Place robot at table center on its surface
            startOrientation = p.getQuaternionFromEuler([0, 0, 0])
            robotId = p.loadURDF("franka_panda/panda.urdf", startPos, startOrientation, useFixedBase=1)
            num_joints = p.getNumJoints(robotId)
            joint_info = [p.getJointInfo(robotId, i) for i in range(num_joints)]
            controllable_joints = [i for i, info in enumerate(joint_info) if info[2] == p.JOINT_REVOLUTE]

            # add cam
            IMG_WIDTH = 600
            IMG_HEIGHT = 600
            view_matrix = p.computeViewMatrix(
                cameraEyePosition=[2.2, 0.0, 2.6],
                cameraTargetPosition=[-0.8, 0, 0.3],
                cameraUpVector=[0, 0, 1]
            )
            projection_matrix = p.computeProjectionMatrixFOV(
                fov=60.0,
                aspect=IMG_WIDTH / IMG_HEIGHT,
                nearVal=0.1,
                farVal=100.0
            )

            viz_cnt=0
            for ni in range(args.n_test_env):
                if _scores[ni]<=0:
                    continue
                viz_cnt+=1
                if viz_cnt>5:
                    break

                seg_i = 0
                for i, joint_index in enumerate(controllable_joints):
                    target_pos = _trajs[seg_i, ni, i]
                    p.resetJointState(bodyUniqueId=robotId, jointIndex=joint_index, targetValue=target_pos)
                p.stepSimulation()
                width, height, rgb_pixels, depth_pixels, segmentation_mask = p.getCameraImage(
                    width=IMG_WIDTH,
                    height=IMG_HEIGHT,
                    viewMatrix=view_matrix,
                    projectionMatrix=projection_matrix
                )
                frame = np.reshape(rgb_pixels, (IMG_HEIGHT, IMG_WIDTH, 4))[:, :, :3]
                plt.imshow(frame)
                ax = plt.gca()
                ax.set_xticks([])
                ax.set_yticks([])
                plt.tight_layout()
                plt.savefig("%s/test_sim_2arm_%04d.png"%(args.viz_dir, ni), bbox_inches='tight', pad_inches=0.1)
                plt.savefig("%s/test_sim_2arm_%04d.pdf"%(args.viz_dir, ni), bbox_inches='tight', pad_inches=0.1)
                plt.close()
            p.disconnect()

        elif args.env=="drone":
            import pybullet as p
            import pybullet_data
            physicsClient = p.connect(p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, 0)
            planeId = p.loadURDF("plane.urdf", [0, 0, -1.0])

            SCALE=10.0

            startPos = [0, 0, 0.5]
            startOrientation = p.getQuaternionFromEuler([0, 0, 0])
            droneId = p.loadURDF("./tgpo/custom_envs/urdf/cf2p.urdf", startPos, startOrientation, globalScaling=1)

            # set the scene
            color_idx = 0
            color_list = ["#bb0000", "#00bb00", "#0000bb", "#ff7500"]

            for key in env_params.object_dict:
                obj_array = env_params.object_dict[key]
                alpha_factor = 1.0
                if "x" in key:
                    continue
                elif "A" in key and key.split("A")[1].isnumeric():
                    obj_color = color_list[color_idx]
                    color_idx = (color_idx + 1) % len(color_list)
                    alpha_factor = 0.25
                elif "W" in key:
                    continue
                elif "B" in key or "E" in key or "G" in key:
                    obj_color = "#CCCCCC"
                elif "K" in key and key.split("K")[1].isnumeric():
                    obj_color = "#1dbc60"
                    alpha_factor = 0.25
                elif "D" in key and key.split("D")[1].isnumeric():
                    obj_color = "#ff0000"
                    alpha_factor = 0.25
                else:
                    obj_color = color_list[color_idx]
                    color_idx = (color_idx + 1) % len(color_list)
                    alpha_factor = 0.25

                if obj_array[1]==2:  # circle case
                    sphere_visual_shape = p.createVisualShape(p.GEOM_SPHERE, radius=obj_array[5], rgbaColor=hex_to_rgba(obj_color, alpha_factor))  # [0, 1, 0, 1]
                    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=sphere_visual_shape,
                                      basePosition=[obj_array[2], obj_array[3], obj_array[4]])
                elif obj_array[1]==3:  # cube case
                    lower_x = obj_array[2] - obj_array[5]
                    lower_y = obj_array[3] - obj_array[6]
                    cube_visual_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[obj_array[5], obj_array[6], obj_array[7]], rgbaColor=hex_to_rgba(obj_color, alpha_factor)) # [1, 0, 0, 1])
                    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=cube_visual_shape,
                                      basePosition=[obj_array[2], obj_array[3], obj_array[4]])
                elif obj_array[1]==0: # disk->cylinder
                    cylinder_visual_shape = p.createVisualShape(p.GEOM_CYLINDER, radius=obj_array[5], length=obj_array[7], rgbaColor=hex_to_rgba(obj_color, alpha_factor))
                    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=cylinder_visual_shape,
                                      basePosition=[obj_array[2], obj_array[3], obj_array[4]])
                else:
                    print("Unrecognized obj_type=",obj_array[1],"for key",key)
                    raise NotImplementedError

            # add cam
            IMG_WIDTH = 600
            IMG_HEIGHT = 600
            view_matrix = p.computeViewMatrix(
                cameraEyePosition=[-4.5, -4.5, 7.0],
                cameraTargetPosition=[-0.0, 0, 0.0],
                cameraUpVector=[0, 0, 1]
            )
            projection_matrix = p.computeProjectionMatrixFOV(
                fov=60.0,
                aspect=IMG_WIDTH / IMG_HEIGHT,
                nearVal=0.1,
                farVal=100.0
            )

            viz_cnt=0
            for ni in range(args.n_test_env):
                if _scores[ni]<=0:
                    continue
                viz_cnt+=1
                if viz_cnt>1:
                    break

                seg_i = 0

                for seg_i in range(0, args.nt, 2):
                    a = transparent_color = max(0.1, 1 - 1.0*seg_i/args.nt)
                    droneId_ = p.loadURDF("./tgpo/custom_envs/urdf/cf2p.urdf",
                                          _trajs[seg_i, ni, 0:3],
                                          p.getQuaternionFromEuler(_trajs[seg_i, ni, 6:9]), globalScaling=SCALE)

                    base_visual_data = p.getVisualShapeData(droneId_, -1)
                    if base_visual_data:
                        original_color = base_visual_data[0][7]
                        new_color = [original_color[0] * a, original_color[1] * a + (1-a), original_color[2] * a + (1-a), transparent_color]
                        p.changeVisualShape(droneId_, -1, rgbaColor=new_color)
                    num_joints = p.getNumJoints(droneId_)
                    # 5. Loop through all the links (propellers, etc.) and apply the color to them too
                    for i in range(num_joints):
                        link_visual_data = p.getVisualShapeData(droneId_, i)
                        if link_visual_data:
                            original_color = link_visual_data[0][7]
                            new_color = [original_color[0] * a, original_color[1] * a + (1-a), original_color[2] * a + (1-a), transparent_color]
                            p.changeVisualShape(droneId_, i, rgbaColor=new_color)

                width, height, rgb_pixels, depth_pixels, segmentation_mask = p.getCameraImage(
                    width=IMG_WIDTH,
                    height=IMG_HEIGHT,
                    viewMatrix=view_matrix,
                    projectionMatrix=projection_matrix
                )
                frame = np.reshape(rgb_pixels, (IMG_HEIGHT, IMG_WIDTH, 4))[:, :, :3]
                plt.imshow(frame)
                ax = plt.gca()
                ax.set_xticks([])
                ax.set_yticks([])
                plt.tight_layout()
                plt.savefig("%s/test_sim_3drone_%04d.png"%(args.viz_dir, ni), bbox_inches='tight', pad_inches=0.1)
                plt.savefig("%s/test_sim_3drone_%04d.pdf"%(args.viz_dir, ni), bbox_inches='tight', pad_inches=0.1)
                plt.close()
            p.disconnect()

        elif args.env=="ant":
            scene_utils.plot_contour_plots(2, env_params.tvar_range[0], env_params.tvar_range[1],
                        _tvars, _scores, _return_val, _rewards, _values, args.viz_dir, prefix="TESTVIZ_", test=True)

            # draw animation
            n_videos = 24
            render_sys = mjcf.loads(env._env._env._env.xml_str)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(render_sys.mj_model, cam)
            cam.lookat = np.array([0.0, -0.5, 0.0])
            cam.distance = 18.0
            cam.elevation = -60

            for video_i in range(n_videos):
                print("video", video_i, "...", _scores[video_i], _scores[video_i]>0)
                if _scores[video_i]>0:
                    trajs_rollout = [xxx for xxx in _trajs[:, video_i, :31]]
                    image_bytes, frames, bak_data = scene_utils.render_ant(render_sys.tree_replace({'opt.timestep': 0.05}), trajs_rollout, camera=cam, return_images=True)

                    np.savez("%s/test_data_%03d.npz"%(args.viz_dir, video_i), data=bak_data)

                    frame_init = Image.fromarray(bak_data[0])
                    frame_init.save("%s/test_sim_init.png"%(args.viz_dir))

                    timelapse_image = scene_utils.create_timelapse(bak_data, threshold=1, start_alpha=240, end_alpha=150, start=15, end=180, freq=10)
                    timelapse_image.save("%s/test_sim_%03d_t1_%03d_t2_%03d_%s.png"%(
                                args.viz_dir, video_i, _tvars[video_i,0], _tvars[video_i,1], _scores[video_i]>0))

                    with open("%s/test_sim_%03d_t1_%03d_t2_%03d_%s.gif"%(
                                args.viz_dir, video_i, _tvars[video_i,0], _tvars[video_i,1], _scores[video_i]>0), 'wb') as f:
                        f.write(image_bytes)
        return

    # 0-normal
    t_test0_start=time.perf_counter()
    new_runner_state, traj_batch, trace, rob_score, stl_acc = \
        new_rollout_and_eval_stl(env_state, obsv, test_rng, None, n_test)
    jax.block_until_ready(rob_score)
    t_test0_end=time.perf_counter()
    rob_score_single = rob_score[:, 0]
    print_stl_metric_line(rob_score_single, keyword="Testing-One")
    res_d["stl_acc_0"] = jnp.mean(rob_score_single>0)
    res_d["times"]["test_0"] = t_test0_end - t_test0_start

    if args.plot_corr:
        _scores = rob_score[:, 0]
        _values = jnp.swapaxes(traj_batch.value, 0, 1)[:, 0].reshape(args.n_test_env,)
        scene_utils.plot_corr(_values, _scores, "../%s/zcorr_%s_%s.pdf"%(utils.THE_EXP_ROOT_DIR, args.env, args.stl_type))
        return

    # 0-normal (n_tries)
    t_test_sim_start=time.perf_counter()
    if args.env=="ant" and args.method=="tau-mdp":
        new_runner_state, traj_batch, trace, rob_score, stl_acc = \
            new_rollout_and_eval_stl(dup_env_state, dup_obsv, test_rng, None, n_test * n_tries, get_last=True)
    elif args.method=="tau-mdp" and args.env=="unicycle" and args.nt>500:
        new_runner_state, traj_batch, trace, rob_score, stl_acc = \
            new_rollout_and_eval_stl(dup_env_state, dup_obsv, test_rng, None, n_test * n_tries, get_last=True)
    else:
        new_runner_state, traj_batch, trace, rob_score, stl_acc = \
            new_rollout_and_eval_stl(dup_env_state, dup_obsv, test_rng, None, n_test * n_tries)

    rob_score_sim_best, sim_best_indices = jax.lax.top_k(rob_score[:,0].reshape(n_test, n_tries), k=1)
    rob_score_sim_best = rob_score_sim_best[:,0]
    sim_best_indices = sim_best_indices[:,0]
    jax.block_until_ready(rob_score_sim_best)
    t_test_sim_end=time.perf_counter()
    print_stl_metric_line(rob_score_sim_best, keyword="Testing-Sim")
    res_d["stl_acc_sim"] = jnp.mean(rob_score_sim_best>0)
    res_d["times"]["test_sim"] = t_test_sim_end - t_test_sim_start


    # bayesian
    if args.method=="ours" and (args.bayesian or args.test_bayesian):
        t_test_bay_start=time.perf_counter()
        runner_state = (train_state, dup_env_state, dup_obsv, test_rng)
        updated_tvars, critic_values, tvars_infos = get_tvars_pure(
            train_state, dup_obsv, test_rng, env_params, args, n_test * n_tries, config["NUM_UPDATES"], config["NUM_UPDATES"], normalize_wrapper)
        jax.block_until_ready(updated_tvars)
        t_test_bay_mid=time.perf_counter()
        mcmc_runner_state, mcmc_traj_batch, mcmc_trace, mcmc_rob_score, mcmc_stl_acc = \
            new_rollout_and_eval_stl(dup_env_state, dup_obsv, test_rng, updated_tvars, n_test * n_tries)
        jax.block_until_ready(mcmc_rob_score)
        t_test_bay_end=time.perf_counter()

        print_stl_metric_line(mcmc_rob_score[:,0].reshape(n_test, n_tries)[:,0], keyword="Testing-Bay-One")
        res_d["stl_acc_bayesian_one"] = jnp.mean(mcmc_rob_score[:,0].reshape(n_test, n_tries)[:,0]>0)

        critic_2d = critic_values.reshape(n_test, n_tries)
        score_2d = mcmc_rob_score[:,0].reshape(n_test, n_tries)
        heur_indices = jnp.argmax(critic_2d, axis=1)
        heur_scores = score_2d[row_indices, heur_indices]

        print_stl_metric_line(heur_scores, keyword="Testing-Bay-Cri")
        res_d["stl_acc_bayesian_critic"] = jnp.mean(heur_scores>0)

        sim_best_scores = jnp.max(score_2d, axis=-1)
        print_stl_metric_line(sim_best_scores, keyword="Testing-Bay-Sim")
        res_d["stl_acc_bayesian_sim"] = jnp.mean(sim_best_scores>0)
        res_d["times"]["test_bayesian"] = t_test_bay_end - t_test_bay_start
        res_d["times"]["test_bayesian_prep"] = t_test_bay_mid - t_test_bay_start

    # keep-top-tvars
    if args.method=="ours" and args.keep_top_tvars:
        # for each scene, use top-k tvars, find the highest critic / or highest stl from roll-out
        # and then use it for the policy input to generate the final trajectory
        _, _, _, _, last_tvars, last_tvars_val = carry
        res_d["last_tvars"] = last_tvars
        res_d["last_tvars_val"] = last_tvars_val
        t_test_keep_start=time.perf_counter()

        _, top_indices = jax.lax.top_k(last_tvars_val, k=n_tries)
        dup_top_tvars=jnp.tile(last_tvars[top_indices], (n_test, 1))

        # compute critic value and rank
        sample_obsv = jax.tree_util.tree_map(make_repeat(n_tries), obsv)
        new_sample_obsv = sample_obsv.at[:, n_dim - n_tvar:n_dim].set(dup_top_tvars)
        _, sample_value = train_state.apply_fn(train_state.params, normalize_wrapper(new_sample_obsv))
        sample_value2d = sample_value.reshape(n_test, n_tries)
        sample_tvars_3d = dup_top_tvars.reshape(n_test, n_tries, n_tvar)

        repeat_KK_func = make_repeat(n_tries)
        ktm_obsv = jax.tree_util.tree_map(repeat_KK_func, obsv)
        ktm_env_state = jax.tree_util.tree_map(repeat_KK_func, env_state)
        ktm_runner_state, ktm_traj_batch, ktm_trace, ktm_rob_score, ktm_stl_acc = \
            new_rollout_and_eval_stl(ktm_env_state, ktm_obsv, test_rng, dup_top_tvars, n_test * n_tries)
        jax.block_until_ready(ktm_rob_score)
        ktm_rob_score_2d = jnp.reshape(ktm_rob_score[:, 0], (n_test, n_tries))
        t_test_keep_end=time.perf_counter()
        res_d["times"]["test_topk_tvar"] = base_time = t_test_keep_end - t_test_keep_start

        # for loop n_sub (but because rollout rng depend on shape cause diff; so result slight diff than rollout n=TOPK case)
        for n_sub in [1, 3, 5, 10]:
            # cri-wise TODO(can we further optimize for this?)
            t_test_keep_cri_i_start = time.perf_counter()
            _, topk_indices = jax.lax.top_k(sample_value2d[:, :n_sub], k=TOPK)
            kt_rob_score = jnp.take_along_axis(ktm_rob_score_2d[:, :n_sub], topk_indices, axis=1).reshape(n_test * TOPK)
            kt_stl_acc = jnp.mean(kt_rob_score>0)
            jax.block_until_ready(kt_stl_acc)
            t_test_keep_cri_i_end = time.perf_counter()
            res_d["times"]["test_topk_tvar_critic_n%d"%(n_sub)] = base_time + t_test_keep_cri_i_end - t_test_keep_cri_i_start
            print_stl_metric_line(kt_rob_score, keyword="Testing-KeepT-Cri (n=%2d)"%(n_sub))
            res_d["stl_acc_topk_tvar_critic_n%d"%(n_sub)] = kt_stl_acc
            if n_sub == n_tries:
                res_d["stl_acc_topk_tvar_critic"] = kt_stl_acc
                res_d["times"]["test_topk_tvar_critic"] = res_d["times"]["test_topk_tvar_critic_n%d"%(n_sub)]

            # sim-wise
            t_test_keep_sim_i_start = time.perf_counter()
            ktm_rob_score2d_best = jnp.max(ktm_rob_score_2d[:, :n_sub], axis=-1)
            ktm_stl_acc = jnp.mean(ktm_rob_score2d_best>0)
            jax.block_until_ready(ktm_stl_acc)
            t_test_keep_sim_i_end = time.perf_counter()
            res_d["times"]["test_topk_tvar_sim_n%d"%(n_sub)] = base_time + t_test_keep_sim_i_end - t_test_keep_sim_i_start
            print_stl_metric_line(ktm_rob_score2d_best, keyword="Testing-KeepT-Sim (n=%2d)"%(n_sub))
            res_d["stl_acc_topk_tvar_sim_n%d"%(n_sub)] = ktm_stl_acc
            if n_sub == n_tries:
                res_d["stl_acc_topk_tvar_sim"] = ktm_stl_acc
                res_d["times"]["test_topk_tvar_sim"] = res_d["times"]["test_topk_tvar_sim_n%d"%(n_sub)]

    # sampling-critic
    if args.method=="ours" and args.max_critic:
        t_test_samp_critic_start=time.perf_counter()
        sample_obsv = jax.tree_util.tree_map(make_repeat(args.n_max_critic), obsv)
        tvar_sample_key, _ = jax.random.split(test_rng)
        sample_tvars = jax.random.uniform(
            tvar_sample_key,
            shape=(args.n_test_env*args.n_max_critic, args.n_tvar),
            minval=env_params.tvar_range[:, 0],
            maxval=env_params.tvar_range[:, 1],
        )
        new_sample_obsv = sample_obsv.at[:, n_dim - n_tvar:n_dim].set(sample_tvars)
        _, sample_value = train_state.apply_fn(train_state.params, normalize_wrapper(new_sample_obsv))
        sample_value2d = sample_value.reshape(args.n_test_env, args.n_max_critic)
        sample_tvars_3d = sample_tvars.reshape(args.n_test_env, args.n_max_critic, n_tvar)
        _, topk_indices = jax.lax.top_k(sample_value2d, k=TOPK)
        best_sample_tvars = jnp.take_along_axis(sample_tvars_3d, topk_indices[:, :, None], axis=1).reshape(args.n_test_env * TOPK, n_tvar)
        bs_obsv = jax.tree_util.tree_map(repeat_K_func, obsv)
        bs_env_state = jax.tree_util.tree_map(repeat_K_func, env_state)
        bs_runner_state, bs_traj_batch, bs_trace, bs_rob_score, bs_stl_acc = \
            new_rollout_and_eval_stl(bs_env_state, bs_obsv, test_rng, best_sample_tvars, n_test * TOPK)
        jax.block_until_ready(bs_rob_score)
        t_test_samp_critic_end=time.perf_counter()
        res_d["times"]["test_samp_critic"] = t_test_samp_critic_end - t_test_samp_critic_start

        print_stl_metric_line(bs_rob_score[:,0], keyword="Testing-Critic")
        res_d["stl_acc_samp_critic"] = bs_stl_acc


    t_main_func_end=time.perf_counter()
    res_d["times"]["walltime"] = t_main_func_end - t_main_func_start
    res_d = jax_to_numpy(res_d) # jnp->np
    np.savez("%s/results.npz"%(args.exp_dir_full),data=res_d)


    # PLOTTING & DATA
    # specify data source
    if args.method=="ours" and args.max_critic:
        _trajs = bs_traj_batch.obs
        _tvars = _trajs[:,:,TVAR_START_IDX:TVAR_END_IDX]
        _scores = bs_rob_score[:, 0]
        _values = jnp.swapaxes(bs_traj_batch.value, 0, 1)[:, 0]
        _rewards = jnp.swapaxes(bs_traj_batch.reward, 0, 1)[:, :env_params.nt]
        _return_val = compute_discounted_returns(_rewards, gamma=config["GAMMA"])[:, 0]
        _last_reward = np.array(_rewards)[:, -1]
    else:
        _trajs = jnp.swapaxes(trace.reshape(args.n_test_env, args.n_test_tries, args.nt, trace.shape[-1])[row_indices, sim_best_indices], 0, 1)
        _tvars = _trajs[:,:,TVAR_START_IDX:TVAR_END_IDX] if args.method=="ours" else None
        _scores = rob_score_sim_best
        _values = jnp.swapaxes(traj_batch.value, 0, 1)[:, 0].reshape(args.n_test_env, args.n_test_tries)[row_indices, sim_best_indices]
        _rewards = jnp.swapaxes(traj_batch.reward, 0, 1)[:, :env_params.nt].reshape(args.n_test_env, args.n_test_tries, env_params.nt)[row_indices, sim_best_indices]
        _return_val = compute_discounted_returns(_rewards, gamma=config["GAMMA"])[:, 0]
        _last_reward = np.array(_rewards)[:, -1]

    # simulation plot
    visualize_func(_trajs, None, env_params, "%s/eval_viz_zfull_dense.png"%(args.viz_dir,),
                   n_rows=5, n_cols=5, cache_plot={"tvars":_tvars, "grid":args.grid})

    # histogram
    if args.method=="ours":
        scene_utils.plot_historams({"STL score": _scores, "Reward-1":_rewards[:,-1], "Return0":_return_val, "Critic":_values},
                                    "%s/eval_histograms.png"%(args.viz_dir))

        # sorted by critic values
        scene_utils.plot_sorted_bar_plots(np.argsort(-_values),
                {"Critic": _values, "STL score": _scores, "Last reward": _last_reward, "Epi return": _return_val},
                {1:0.0}, "%s/eval_sorted_bar_plots.png"%(args.viz_dir))

        # contour plots
        tvar = _tvars[0, :, :2]
        if env_params.n_tvar==1:
            scene_utils.plot_contour_plots(1, env_params.tvar_range[0], None, tvar, _scores, _return_val, _rewards, _values, args.viz_dir)
        else:
            scene_utils.plot_contour_plots(2, env_params.tvar_range[0], env_params.tvar_range[1], tvar, _scores, _return_val, _rewards, _values, args.viz_dir)

    # save data
    if args.save_data:
        np.savez("%s/traces.npz"%(args.exp_dir_full), data={
            "trajs": _trajs, "value": _values, "score": _scores,
            "last_reward": _last_reward, "return_val": _return_val})


def run(experiment_args):
    """Bind one experiment configuration and run the original training pipeline.

    JIT closures capture this configuration; run separate experiments in separate
    processes, as in the supplied reproduction scripts.
    """
    global args, N_DIM, M_DIM, STL_N_OBS, low_M_DIM, USE_DISCRETE, TVAR_START_IDX
    args = experiment_args
    N_DIM, M_DIM, STL_N_OBS = args.N_DIM, args.M_DIM, args.STL_N_OBS
    low_M_DIM = 8
    USE_DISCRETE = False
    TVAR_START_IDX = N_DIM
    start = time.perf_counter()
    main()
    print("Finished in %.3f seconds" % (time.perf_counter() - start))
