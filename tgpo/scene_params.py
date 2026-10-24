import chex
import jax.numpy as jnp
from flax import struct
from gymnax.environments.environment import EnvParams
from flax.core import FrozenDict


@struct.dataclass
class SimpleParams(EnvParams):
    n_dim: int = None
    m_dim: int = None
    min_x: jnp.ndarray=jnp.array([-4.0, -4.0])
    max_x: jnp.ndarray=jnp.array([4.0, 4.0])
    min_action: float=-1.0
    max_action: float=+1.0
    dt: float = None  # time step
    nt: int = None
    n_tvar: int=None
    tvar_range: jnp.ndarray=None
    apt_w1: jnp.ndarray=None
    apt_w2: jnp.ndarray=None
    apt_b1: jnp.ndarray=None
    apt_b2: jnp.ndarray=None
    n_reach: int = None,
    n_invar: int = None,
    env_map: chex.Array = jnp.array([
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0]
    ])
    object_dict: FrozenDict = FrozenDict({
    # object_name: obj_id, type, x, y, z, dx, dy, dz 
    # type (0-circle, 1-square, 2-sphere, 3-cube)
    }),
    object_list: chex.Array = None,
    t_start: int = None,
    t_end: int = None,
    tau_ranges: jnp.ndarray=None,
    taus: jnp.ndarray=None,
    n_Fs: int = None,
    n_Gs: int = None,
    
    def __hash__(self):
        return hash((self.n_dim, self.m_dim, self.n_tvar, self.dt, self.nt, self.n_reach, self.n_invar))