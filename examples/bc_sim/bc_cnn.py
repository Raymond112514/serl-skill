#!/usr/bin/env python3
"""Behavior cloning on Franka lift-cube demos with a trainable CNN encoder."""

import os

import gym
import jax
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints

from serl_launcher.agents.continuous.bc import BCAgent
from serl_launcher.data.data_store import (
    MemoryEfficientReplayBufferDataStore,
    populate_data_store,
)
from serl_launcher.utils.launcher import make_bc_agent, make_wandb_logger
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper

import franka_sim  # noqa: F401

FLAGS = flags.FLAGS

flags.DEFINE_string("env", "PandaPickCubeVision-v0", "Name of environment.")
flags.DEFINE_string("exp_name", "serl_bc_cnn_1cube", "Name of the experiment for wandb logging.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("batch_size", 256, "Batch size.")
flags.DEFINE_integer("max_steps", 5000, "Maximum number of training steps.")
flags.DEFINE_integer("checkpoint_period", 500, "Period to save checkpoints.")
flags.DEFINE_integer("replay_buffer_capacity", 10000, "Replay buffer capacity.")
flags.DEFINE_string("encoder_type", "small", "Encoder type.")
flags.DEFINE_string(
    "demo_path",
    "/home/raymond112514/serl-skill/examples/async_drq_sim/franka_lift_cube_image_20_trajs.pkl",
    "Path to the demo data.",
)
flags.DEFINE_string(
    "checkpoint_path",
    "/home/raymond112514/serl-skill/checkpoints/bc_cnn_1cube",
    "Path to save checkpoints.",
)
flags.DEFINE_boolean("debug", False, "Debug mode disables wandb logging.")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def make_env():
    env = gym.make(FLAGS.env)
    env = SERLObsWrapper(env)
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
    return env


def save_checkpoint(agent, step):
    checkpoints.save_checkpoint(
        FLAGS.checkpoint_path,
        agent.state,
        step=step,
        keep=30,
        overwrite=True,
    )
    print(f"saved checkpoint {step}", flush=True)


def main(_):
    assert FLAGS.batch_size % num_devices == 0
    env = make_env()
    image_keys = [key for key in env.observation_space.keys() if key != "state"]

    agent: BCAgent = make_bc_agent(
        FLAGS.seed,
        env.observation_space.sample(),
        env.action_space.sample(),
        encoder_type=FLAGS.encoder_type,
        image_keys=image_keys,
    )
    agent = jax.device_put(jax.tree.map(np.array, agent), sharding.replicate())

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
        if step % 50 == 0:
            wandb_logger.log(info, step=step)
            print(
                f"step {step}: actor_loss={float(info['actor_loss']):.4f} "
                f"mse={float(info['mse']):.4f}",
                flush=True,
            )

        if (step + 1) % FLAGS.checkpoint_period == 0:
            save_checkpoint(agent, step + 1)


if __name__ == "__main__":
    app.run(main)
