"""PPO training script for single-UAV exploration."""

import os
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from rl_exploration_env.envs.single_uav_exploration import SingleUAVExploration
from rl_exploration_env.utils.curriculum import CurriculumScheduler


def make_env(rank, seed=0, config=None):
    """Create a single environment instance for parallel training."""
    def _init():
        env = SingleUAVExploration(config=config)
        env.reset(seed=seed + rank)
        return env
    return _init


def train(args):
    # Environment config
    config = {
        "sim_dt": args.sim_dt,
        "max_steps": args.max_steps,
        "map_x": args.map_size,
        "map_y": args.map_size,
        "map_z": 3.0,
        "num_obstacles": args.num_obstacles,
        "exploration_threshold": args.explore_threshold,
    }

    # Create vectorized environment
    if args.num_envs > 1:
        env = SubprocVecEnv([make_env(i, seed=args.seed, config=config)
                             for i in range(args.num_envs)])
    else:
        env = DummyVecEnv([make_env(0, seed=args.seed, config=config)])
    env = VecMonitor(env)

    # Eval environment
    eval_env = DummyVecEnv([make_env(0, seed=args.seed + 1000, config=config)])
    eval_env = VecMonitor(eval_env)

    # Callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix="ppo_exploration",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=args.log_dir,
        log_path=args.log_dir,
        eval_freq=args.save_freq,
        n_eval_episodes=5,
        deterministic=True,
    )

    # PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn="relu",
        ),
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb"),
        seed=args.seed,
    )

    # Train
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_cb, eval_cb],
        progress_bar=True,
    )

    # Save final model
    model.save(os.path.join(args.log_dir, "ppo_exploration_final"))
    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPO Training for UAV Exploration")
    parser.add_argument("--num_envs", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--total_timesteps", type=int, default=5_000_000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--n_steps", type=int, default=2048, help="Steps per update")
    parser.add_argument("--batch_size", type=int, default=256, help="Minibatch size")
    parser.add_argument("--n_epochs", type=int, default=10, help="Optimization epochs per update")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip_range", type=float, default=0.2, help="PPO clip range")
    parser.add_argument("--ent_coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--vf_coef", type=float, default=0.5, help="Value function coefficient")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, help="Max gradient norm")
    parser.add_argument("--map_size", type=float, default=30.0, help="Map size (meters)")
    parser.add_argument("--num_obstacles", type=int, default=25, help="Number of obstacles")
    parser.add_argument("--max_steps", type=int, default=500, help="Max steps per episode")
    parser.add_argument("--explore_threshold", type=float, default=0.95, help="Exploration completion threshold")
    parser.add_argument("--sim_dt", type=float, default=0.1, help="Simulation timestep")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_dir", type=str, default="./logs/ppo/", help="Logging directory")
    parser.add_argument("--save_freq", type=int, default=50_000, help="Checkpoint save frequency")

    args = parser.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    train(args)
