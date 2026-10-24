"""Feedforward and recurrent actor-critic policies used by TGPO and baselines."""

from functools import partial
from typing import Sequence

import distrax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.linen.initializers import constant, orthogonal


class ScannedRNN(nn.Module):
    hidden_dim: int

    def setup(self):
        self.gru = nn.GRUCell(features=self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)))

    @partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        rnn_state = carry
        ins, resets = x
        new_rnn_state, y = self.gru(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        return jnp.zeros((batch_size, hidden_size))


class ActorCriticRNN(nn.Module):
    action_dim: Sequence[int]
    activation: str
    hidden_dim: int

    @nn.compact
    def __call__(self, hidden, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        obs, dones = x

        embedding = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(obs)
        embedding = activation(embedding)

        rnn_in = (embedding, dones)

        # FIX: Pass the hidden_dim to ScannedRNN during its creation.
        hidden, embedding = ScannedRNN(hidden_dim=self.hidden_dim)(hidden, rnn_in)

        actor_mean = nn.Dense(self.hidden_dim, kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        critic = nn.Dense(self.hidden_dim, kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return hidden, pi, jnp.squeeze(critic, axis=-1)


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
