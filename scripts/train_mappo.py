"""MAPPO training script for multi-UAV exploration.

Uses CleanRL-style MAPPO implementation.
Reference: https://github.com/vwxyzjn/cleanrl
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from rl_exploration_env.envs.multi_uav_exploration import MultiUAVExploration


# Simple MAPPO network
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, num_agents):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, act_dim), nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim * num_agents, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs, global_obs):
        mean = self.actor(obs)
        std = self.log_std.exp()
        value = self.critic(global_obs)
        return mean, std, value

    def get_action(self, obs, global_obs):
        with torch.no_grad():
            mean, std, value = self.forward(obs, global_obs)
            dist = Normal(mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, value.squeeze(-1)


def train(args):
    env = MultiUAVExploration(config={
        "num_agents": args.num_agents,
        "map_x": args.map_size,
        "map_y": args.map_size,
        "max_steps": args.max_steps,
    })

    obs_shape = env.observation_spaces["uav_0"].shape[0]
    act_dim = env.action_spaces["uav_0"].shape[0]

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    ac = ActorCritic(obs_shape, act_dim, args.num_agents).to(device)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)

    # PPO storage
    obs_buf = []
    act_buf = []
    logp_buf = []
    rew_buf = []
    val_buf = []
    done_buf = []

    episode_reward = 0.0
    obs, _ = env.reset(seed=args.seed)

    for update in range(args.num_updates):
        # Collect rollout
        for step in range(args.n_steps):
            global_obs = np.concatenate([obs[f"uav_{i}"] for i in range(args.num_agents)])

            obs_tensor = torch.tensor(obs["uav_0"], dtype=torch.float32, device=device).unsqueeze(0)
            global_obs_tensor = torch.tensor(global_obs, dtype=torch.float32, device=device).unsqueeze(0)

            action, log_prob, value = ac.get_action(obs_tensor, global_obs_tensor)

            actions = {f"uav_{i}": action.squeeze(0).cpu().numpy() for i in range(args.num_agents)}
            next_obs, rewards, terms, truncs, infos = env.step(actions)
            dones = {k: terms[k] or truncs[k] for k in terms}

            obs_buf.append(obs["uav_0"])
            act_buf.append(action.squeeze(0).cpu().numpy())
            logp_buf.append(log_prob.item())
            val_buf.append(value.item())
            done_buf.append(float(any(dones.values())))

            total_reward = sum(rewards.values()) / len(rewards)
            rew_buf.append(total_reward)

            obs = next_obs
            episode_reward += total_reward

            if any(dones.values()):
                obs, _ = env.reset()
                if (update + 1) % 10 == 0:
                    print(f"Update {update}, Episode reward: {episode_reward:.2f}")
                episode_reward = 0.0

        # Compute returns (GAE)
        returns = []
        R = 0.0
        for r, d in zip(reversed(rew_buf), reversed(done_buf)):
            R = r + args.gamma * R * (1 - d)
            returns.insert(0, R)

        # PPO update
        obs_arr = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        act_arr = torch.tensor(np.array(act_buf), dtype=torch.float32, device=device)
        old_logp = torch.tensor(logp_buf, dtype=torch.float32, device=device)
        returns = torch.tensor(returns, dtype=torch.float32, device=device)
        values = torch.tensor(val_buf, dtype=torch.float32, device=device)
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        global_obs_arr = obs_arr  # simplified: use local obs as global

        for _ in range(args.n_epochs):
            _, _, new_values = ac(obs_arr, global_obs_arr)
            mean, std, _ = ac(obs_arr, global_obs_arr)
            dist = Normal(mean, std)
            new_logp = dist.log_prob(act_arr).sum(-1)

            ratio = torch.exp(new_logp - old_logp)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - args.clip_range, 1 + args.clip_range) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(new_values.squeeze(-1), returns)
            entropy = dist.entropy().mean()

            loss = actor_loss + args.vf_coef * critic_loss - args.ent_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), args.max_grad_norm)
            optimizer.step()

        # Clear buffers
        obs_buf.clear()
        act_buf.clear()
        logp_buf.clear()
        rew_buf.clear()
        val_buf.clear()
        done_buf.clear()

    # Save
    torch.save(ac.state_dict(), os.path.join(args.log_dir, "mappo_exploration.pt"))
    env.close()
    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAPPO Training for Multi-UAV Exploration")
    parser.add_argument("--num_agents", type=int, default=3)
    parser.add_argument("--num_updates", type=int, default=1000)
    parser.add_argument("--n_steps", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--map_size", type=float, default=30.0)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--log_dir", type=str, default="./logs/mappo/")

    args = parser.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    train(args)
