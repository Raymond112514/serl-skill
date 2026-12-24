#!/usr/bin/env python3
"""Flow-matching BC on cube demos with a CNN or a frozen RL CNN encoder."""

import os

import gym
import jax
import numpy as np
import tqdm
from absl import app, flags
from flax.core import unfreeze
from flax.training import checkpoints

from serl_launcher.agents.continuous.flow_bc import FlowBCAgent
from serl_launcher.data.data_store import (
    MemoryEfficientReplayBufferDataStore,
    populate_data_store,
)
from serl_launcher.utils.launcher import make_drq_agent, make_wandb_logger
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper

import franka_sim  # noqa: F401

FLAGS = flags.FLAGS

flags.DEFINE_string("env", "PandaPickCubeVision-v0", "Name of environment.")
flags.DEFINE_string("exp_name", "serl_bc_flow_cnn_1cube", "Wandb experiment name.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("batch_size", 256, "Batch size.")
flags.DEFINE_integer("max_steps", 5000, "Maximum number of training steps.")
flags.DEFINE_integer("checkpoint_period", 500, "Period to save checkpoints.")
flags.DEFINE_integer("replay_buffer_capacity", 10000, "Replay buffer capacity.")
flags.DEFINE_integer("num_integration_steps", 10, "Euler steps used at inference.")
flags.DEFINE_string(
    "demo_path",
    "/home/raymond112514/serl-skill/examples/async_drq_sim/franka_lift_cube_image_20_trajs.pkl",
    "Path to the demo data.",
)
flags.DEFINE_string(
    "checkpoint_path",
    "/home/raymond112514/serl-skill/checkpoints/bc_flow_cnn_1cube",
    "Path to save checkpoints.",
)
flags.DEFINE_boolean(
    "freeze_rl_cnn",
    False,
    "If true, load the DrQ CNN and keep it frozen during flow-matching BC.",
)
flags.DEFINE_string(
    "rl_checkpoint_path",
    "/home/raymond112514/serl-skill/checkpoints/drq_cnn_1cube",
    "Directory of the trained DrQ CNN checkpoints.",
)
flags.DEFINE_integer("rl_checkpoint_step", 20000, "DrQ checkpoint step for the CNN.")
flags.DEFINE_boolean("debug", False, "Debug mode disables wandb logging.")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)
CNN_KEYS = ("encoder_front", "encoder_wrist")


def make_env():
    env = gym.make(FLAGS.env)
    env = SERLObsWrapper(env)
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
    return env


def extract_cnn(params):
    encoder = params["modules_actor"]["encoder"]
    return {key: unfreeze(encoder[key]) for key in CNN_KEYS}


def load_cnn_into_agent(agent_params, cnn_params):
    params = unfreeze(agent_params)
    for key in CNN_KEYS:
        params["modules_actor"]["encoder"][key] = unfreeze(cnn_params[key])
    return params


def restore_frozen_cnn(agent, cnn_params):
    params = load_cnn_into_agent(agent.state.params, cnn_params)
    target_params = load_cnn_into_agent(agent.state.target_params, cnn_params)
    return agent.replace(
        state=agent.state.replace(params=params, target_params=target_params)
    )


def cnn_max_delta(agent, cnn_params):
    current = extract_cnn(agent.state.params)
    deltas = []
    for key in CNN_KEYS:
        leaves = jax.tree_util.tree_leaves(current[key])
        refs = jax.tree_util.tree_leaves(cnn_params[key])
        for value, ref in zip(leaves, refs):
            deltas.append(float(np.max(np.abs(np.asarray(value) - np.asarray(ref)))))
    return max(deltas) if deltas else 0.0


def save_checkpoint(agent, step):
    checkpoints.save_checkpoint(
        FLAGS.checkpoint_path,
        agent.state,
        step=step,
        keep=30,
        overwrite=True,
    )
    print(f"saved checkpoint {step}", flush=True)


def load_rl_cnn(sample_obs, sample_action, image_keys):
    drq = make_drq_agent(
        seed=0,
        sample_obs=sample_obs,
        sample_action=sample_action,
        image_keys=image_keys,
        encoder_type="small",
    )
    restored = checkpoints.restore_checkpoint(
        FLAGS.rl_checkpoint_path,
        target=drq.state,
        step=FLAGS.rl_checkpoint_step,
    )
    print(
        f"loaded frozen CNN from {FLAGS.rl_checkpoint_path} "
        f"step {FLAGS.rl_checkpoint_step}",
        flush=True,
    )
    return extract_cnn(restored.params)


def main(_):
    assert FLAGS.batch_size % num_devices == 0
    env = make_env()
    image_keys = [key for key in env.observation_space.keys() if key != "state"]
    sample_obs = env.observation_space.sample()
    sample_action = env.action_space.sample()

    agent = FlowBCAgent.create(
        jax.random.PRNGKey(FLAGS.seed),
        sample_obs,
        sample_action,
        encoder_type="small",
        image_keys=image_keys,
        use_proprio=True,
        network_kwargs={
            "activations": nn_tanh(),
            "use_layer_norm": False,
            "hidden_dims": [256, 256],
        },
        num_integration_steps=FLAGS.num_integration_steps,
    )

    cnn_params = None
    if FLAGS.freeze_rl_cnn:
        cnn_params = load_rl_cnn(sample_obs, sample_action, image_keys)
        agent = restore_frozen_cnn(agent, cnn_params)

    agent = jax.device_put(jax.tree.map(np.array, agent), sharding.replicate())
    if cnn_params is not None:
        cnn_params = extract_cnn(agent.state.params)

    wandb_logger = make_wandb_logger(
        project="serl_cube",
        description=FLAGS.exp_name,
        debug=FLAGS.debug,
    )

    replay_buffer = MemoryEfficientReplayBufferDataStore(
        env.observation_space,
        env.action_space,
        FLAGS.replay_buffer_capacity,
        image_keys=image_keys,
    )
    replay_buffer = populate_data_store(replay_buffer, [FLAGS.demo_path])
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": FLAGS.batch_size,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    os.makedirs(FLAGS.checkpoint_path, exist_ok=True)
    save_checkpoint(agent, 0)

    for step in tqdm.tqdm(range(FLAGS.max_steps), dynamic_ncols=True):
        batch = next(replay_iterator)
        agent, info = agent.update(batch)
        if cnn_params is not None:
            agent = restore_frozen_cnn(agent, cnn_params)
        if step % 50 == 0:
            wandb_logger.log(info, step=step)
            print(
                f"step {step}: actor_loss={float(info['actor_loss']):.4f} "
                f"mse={float(info['mse']):.4f}",
                flush=True,
            )
        if (step + 1) % FLAGS.checkpoint_period == 0:
            save_checkpoint(agent, step + 1)

    if cnn_params is not None:
        delta = cnn_max_delta(agent, cnn_params)
        print(f"frozen CNN max abs delta after training: {delta:.8f}", flush=True)
    env.close()


def nn_tanh():
    from jax import nn as jnn

    return jnn.tanh


if __name__ == "__main__":
    app.run(main)
