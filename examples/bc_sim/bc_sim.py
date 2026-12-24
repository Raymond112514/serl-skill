#!/usr/bin/env python3
"""Behavior cloning on Franka lift-cube image demos."""

import json
import os
from pathlib import Path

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
flags.DEFINE_string("exp_name", "serl_bc_blue", "Name of the experiment for wandb logging.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("batch_size", 256, "Batch size.")
flags.DEFINE_integer("max_steps", 20000, "Maximum number of training steps.")
flags.DEFINE_integer("checkpoint_period", 2000, "Period to save checkpoints.")
flags.DEFINE_integer("replay_buffer_capacity", 10000, "Replay buffer capacity.")
flags.DEFINE_string("encoder_type", "resnet-pretrained", "Encoder type.")
flags.DEFINE_string(
    "demo_path",
    "/home/raymond112514/serl-skill/examples/async_drq_sim/franka_lift_cube_image_20_trajs.pkl",
    "Path to the demo data.",
)
flags.DEFINE_string(
    "checkpoint_path",
    "/home/raymond112514/serl-skill/checkpoints/bc_blue",
    "Path to save checkpoints.",
)
flags.DEFINE_integer("eval_checkpoint_step", 0, "Evaluate the policy from this checkpoint step.")
flags.DEFINE_bool("eval", False, "Evaluate a saved checkpoint instead of training.")
flags.DEFINE_bool("eval_all", False, "Evaluate every saved checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 20, "Number of trajectories for evaluation.")
flags.DEFINE_float("lift_success_m", 0.2, "Success if the cube is lifted by this many meters.")
flags.DEFINE_string(
    "eval_out",
    "/home/raymond112514/serl-skill/color_renders/bc_blue_checkpoint_eval.json",
    "Path to write evaluation results.",
)
flags.DEFINE_string("background", "blue", "Scene background recorded in the eval JSON.")
flags.DEFINE_boolean("debug", False, "Debug mode disables wandb logging.")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def make_env():
    env = gym.make(FLAGS.env)
    env = SERLObsWrapper(env)
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
    return env


def cube_height(env):
    return float(env.unwrapped._data.sensor("block_pos").data[2])


def list_checkpoint_steps(checkpoint_path):
    steps = []
    for path in Path(checkpoint_path).glob("checkpoint_*"):
        try:
            steps.append(int(path.name.split("_")[-1]))
        except ValueError:
            continue
    return sorted(steps)


def evaluate_checkpoint(agent, env, checkpoint_path, step, n_trajs):
    restored = checkpoints.restore_checkpoint(
        checkpoint_path, target=agent.state, step=step
    )
    agent = agent.replace(state=restored)

    successes = 0
    returns = []
    max_lifts = []
    for episode in range(n_trajs):
        obs, _ = env.reset(seed=episode)
        done = False
        truncated = False
        episode_return = 0.0
        z0 = cube_height(env)
        max_z = z0
        while not (done or truncated):
            actions = agent.sample_actions(
                observations=jax.device_put(obs),
                argmax=True,
            )
            actions = np.clip(np.asarray(jax.device_get(actions)), -1.0, 1.0)
            obs, reward, done, truncated, _ = env.step(actions)
            episode_return += float(reward)
            max_z = max(max_z, cube_height(env))
        lift = max_z - z0
        success = lift >= FLAGS.lift_success_m
        successes += int(success)
        returns.append(episode_return)
        max_lifts.append(lift)
        print(
            f"ckpt {step} episode {episode}: success={int(success)} "
            f"lift={lift:.3f} return={episode_return:.2f}"
        )

    result = {
        "checkpoint": step,
        "episodes": n_trajs,
        "successes": successes,
        "success_rate": successes / n_trajs,
        "mean_return": float(np.mean(returns)),
        "mean_max_lift_m": float(np.mean(max_lifts)),
        "lift_success_m": FLAGS.lift_success_m,
    }
    print(
        f"checkpoint {step}: {successes}/{n_trajs} "
        f"success_rate={result['success_rate']:.2f} "
        f"mean_lift={result['mean_max_lift_m']:.3f}"
    )
    return result


def train(_):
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
    for step in tqdm.tqdm(range(FLAGS.max_steps), dynamic_ncols=True):
        batch = next(replay_iterator)
        agent, info = agent.update(batch)
        if step % 50 == 0:
            wandb_logger.log(info, step=step)
            print(
                f"step {step}: actor_loss={float(info['actor_loss']):.4f} "
                f"mse={float(info['mse']):.4f}"
            )

        if (step + 1) % FLAGS.checkpoint_period == 0:
            checkpoints.save_checkpoint(
                FLAGS.checkpoint_path,
                agent.state,
                step=step + 1,
                keep=20,
                overwrite=True,
            )
            print(f"saved checkpoint {step + 1}")


def evaluate(_):
    env = make_env()
    image_keys = [key for key in env.observation_space.keys() if key != "state"]
    agent: BCAgent = make_bc_agent(
        FLAGS.seed,
        env.observation_space.sample(),
        env.action_space.sample(),
        encoder_type=FLAGS.encoder_type,
        image_keys=image_keys,
    )

    if FLAGS.eval_all:
        steps = list_checkpoint_steps(FLAGS.checkpoint_path)
    else:
        steps = [FLAGS.eval_checkpoint_step]
    if not steps:
        raise FileNotFoundError(f"No checkpoints found in {FLAGS.checkpoint_path}")

    results = []
    for step in steps:
        results.append(
            evaluate_checkpoint(
                agent, env, FLAGS.checkpoint_path, step, FLAGS.eval_n_trajs
            )
        )

    out = {
        "demo_path": FLAGS.demo_path,
        "checkpoint_path": FLAGS.checkpoint_path,
        "background": FLAGS.background,
        "results": results,
    }
    Path(FLAGS.eval_out).parent.mkdir(parents=True, exist_ok=True)
    with open(FLAGS.eval_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {FLAGS.eval_out}")


def main(_):
    if FLAGS.eval or FLAGS.eval_all:
        evaluate(None)
    else:
        train(None)


if __name__ == "__main__":
    app.run(main)
