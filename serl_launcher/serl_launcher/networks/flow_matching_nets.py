from typing import Optional

import flax.linen as nn
import jax.numpy as jnp

from serl_launcher.common.common import default_init


def timestep_embedding(time: jnp.ndarray, dim: int) -> jnp.ndarray:
    """Sinusoidal embedding for a batch of times in [0, 1]."""
    if time.ndim == 0:
        time = time[None]
    half = dim // 2
    freqs = jnp.exp(
        -jnp.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / max(half, 1)
    )
    args = time.astype(jnp.float32)[:, None] * freqs[None, :]
    emb = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
    if dim % 2 == 1:
        emb = jnp.concatenate([emb, jnp.zeros_like(emb[:, :1])], axis=-1)
    return emb


class FlowMatchingPolicy(nn.Module):
    """Observation-conditioned velocity field for linear flow matching."""

    encoder: Optional[nn.Module]
    network: nn.Module
    action_dim: int
    time_embed_dim: int = 32
    stop_gradient_encoder: bool = False

    @nn.compact
    def __call__(
        self,
        observations,
        actions: jnp.ndarray,
        time: jnp.ndarray,
        train: bool = False,
    ) -> jnp.ndarray:
        if self.encoder is None:
            obs_enc = observations
        else:
            obs_enc = self.encoder(
                observations, train=train, stop_gradient=self.stop_gradient_encoder
            )

        if actions.ndim == 1:
            actions = actions[None]
            squeeze = True
        else:
            squeeze = False

        if jnp.ndim(time) == 0:
            time = jnp.broadcast_to(time, (actions.shape[0],))
        elif time.ndim == 1 and time.shape[0] == 1 and actions.shape[0] > 1:
            time = jnp.broadcast_to(time, (actions.shape[0],))

        if obs_enc.ndim == 1:
            obs_enc = obs_enc[None]

        t_emb = timestep_embedding(time, self.time_embed_dim)
        inputs = jnp.concatenate([obs_enc, actions, t_emb], axis=-1)
        outputs = self.network(inputs, train=train)
        velocity = nn.Dense(self.action_dim, kernel_init=default_init())(outputs)
        if squeeze:
            velocity = velocity[0]
        return velocity
