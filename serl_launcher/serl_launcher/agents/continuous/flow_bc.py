from functools import partial
from typing import Iterable, Optional

import flax
import jax
import jax.numpy as jnp
import optax
from flax.core import FrozenDict

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.encoding import EncodingWrapper
from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.networks.flow_matching_nets import FlowMatchingPolicy
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.train_utils import _unpack


class FlowBCAgent(flax.struct.PyTreeNode):
    """Behavior cloning with conditional linear flow matching."""

    state: JaxRLTrainState
    config: dict = nonpytree_field()

    @partial(jax.jit, static_argnames="pmap_axis")
    def update(self, batch: Batch, pmap_axis: str = None):
        if self.config["image_keys"][0] not in batch["next_observations"]:
            batch = _unpack(batch)

        def loss_fn(params, rng):
            rng, time_rng, noise_rng = jax.random.split(rng, 3)
            actions = batch["actions"]
            batch_size = actions.shape[0]
            time = jax.random.uniform(time_rng, (batch_size,), dtype=actions.dtype)
            noise = jax.random.normal(noise_rng, actions.shape, dtype=actions.dtype)
            xt = (1.0 - time)[:, None] * noise + time[:, None] * actions
            target_velocity = actions - noise
            pred_velocity = self.state.apply_fn(
                {"params": params},
                batch["observations"],
                xt,
                time,
                train=True,
                name="actor",
            )
            flow_mse = ((pred_velocity - target_velocity) ** 2).sum(-1)
            loss = flow_mse.mean()
            return loss, {
                "actor_loss": loss,
                "mse": flow_mse.mean(),
            }

        new_state, info = self.state.apply_loss_fns(
            loss_fn, pmap_axis=pmap_axis, has_aux=True
        )
        return self.replace(state=new_state), info

    @partial(jax.jit, static_argnames=("argmax", "num_steps"))
    def sample_actions(
        self,
        observations,
        *,
        seed: Optional[PRNGKey] = None,
        argmax: bool = False,
        num_steps: int = 10,
    ) -> jnp.ndarray:
        action_dim = self.config["action_dim"]
        if argmax or seed is None:
            rng = jax.random.PRNGKey(0)
        else:
            rng = seed

        sample_action = jax.random.normal(rng, (action_dim,))
        dt = 1.0 / num_steps

        def body(step, action):
            time = jnp.asarray(step, dtype=jnp.float32) / num_steps
            velocity = self.state.apply_fn(
                {"params": self.state.params},
                observations,
                action,
                time,
                train=False,
                name="actor",
            )
            return action + dt * velocity

        actions = jax.lax.fori_loop(0, num_steps, body, sample_action)
        return actions

    @classmethod
    def create(
        cls,
        rng: PRNGKey,
        observations: FrozenDict,
        actions: jnp.ndarray,
        encoder_type: str = "small",
        image_keys: Iterable[str] = ("image",),
        use_proprio: bool = True,
        network_kwargs: dict = {
            "hidden_dims": [256, 256],
        },
        learning_rate: float = 3e-4,
        num_integration_steps: int = 10,
    ):
        if encoder_type == "small":
            from serl_launcher.vision.small_encoders import SmallEncoder

            encoders = {
                image_key: SmallEncoder(
                    features=(32, 64, 128, 256),
                    kernel_sizes=(3, 3, 3, 3),
                    strides=(2, 2, 2, 2),
                    padding="VALID",
                    pool_method="avg",
                    bottleneck_dim=256,
                    spatial_block_size=8,
                    name=f"encoder_{image_key}",
                )
                for image_key in image_keys
            }
        else:
            raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

        encoder_def = EncodingWrapper(
            encoder=encoders,
            use_proprio=use_proprio,
            enable_stacking=True,
            image_keys=image_keys,
        )

        network_kwargs = dict(network_kwargs)
        network_kwargs["activate_final"] = True
        networks = {
            "actor": FlowMatchingPolicy(
                encoder_def,
                MLP(**network_kwargs),
                action_dim=actions.shape[-1],
                stop_gradient_encoder=False,
            )
        }
        model_def = ModuleDict(networks)
        tx = optax.adam(learning_rate)

        rng, init_rng = jax.random.split(rng)
        init_time = jnp.zeros((), dtype=jnp.float32)
        params = model_def.init(
            init_rng, actor=[observations, actions, init_time]
        )["params"]

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=tx,
            target_params=params,
            rng=create_rng,
        )
        config = dict(
            image_keys=image_keys,
            action_dim=int(actions.shape[-1]),
            num_integration_steps=num_integration_steps,
        )
        return cls(state, config)
