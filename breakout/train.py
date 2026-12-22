"""Train DQN or Double DQN from scratch in a new run directory."""

import argparse
import csv
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .env import Breakout
from .model import DQN


def epsilon(steps):
    return max(0.1, 1.0 - 0.9 * steps / 1_000_000)


@torch.no_grad()
def targets(online, target, next_states, rewards, terminals, double):
    values = target(next_states)
    if double:
        choices = online(next_states).argmax(dim=1, keepdim=True)
        future = values.gather(1, choices).squeeze(1)
    else:
        future = values.max(dim=1).values
    return rewards + 0.99 * future.masked_fill(terminals, 0)


def update(online, target, optimizer, replay, double):
    batch = random.sample(replay, 32)
    states, actions, rewards, successors, terminals = zip(*batch)
    device = next(online.parameters()).device
    x = torch.as_tensor(np.stack(states), device=device)
    next_x = torch.as_tensor(np.stack(successors), device=device)
    a = torch.as_tensor(actions, dtype=torch.long, device=device)
    r = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    done = torch.as_tensor(terminals, dtype=torch.bool, device=device)

    predicted = online(x).gather(1, a[:, None]).squeeze(1)
    expected = targets(online, target, next_x, r, done, double)
    loss = F.smooth_l1_loss(predicted, expected)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train(env, directory, games, double):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    online = DQN().to(device)
    target = DQN().to(device).eval()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-4)
    replay = deque(maxlen=50_000)
    recent = deque(maxlen=30)
    steps = 0
    print(f"{'Double DQN' if double else 'DQN'} on {device}, writing to {directory}")

    with (directory / "training.csv").open("x", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["game", "steps", "reward", "average_last_30"])
        for game in range(1, games + 1):
            total = 0.0
            for _ in range(5):
                state = env.reset_life()
                while True:
                    if random.random() < epsilon(steps):
                        action = env.action_space.sample()
                    else:
                        action = online.act(state)
                    successor, score, terminal, truncated = env.step(action)
                    reward = float(np.sign(score))
                    # Each stack is a fresh array. Adjacent transitions share it.
                    replay.append((state, action, reward, successor, terminal))
                    state = successor
                    total += reward
                    steps += 1
                    if steps >= 20_000 and steps % 4 == 0:
                        update(online, target, optimizer, replay, double)
                    if steps % 10_000 == 0:
                        target.load_state_dict(online.state_dict())
                    if terminal:
                        break
                if truncated:
                    break

            recent.append(total)
            average = sum(recent) / len(recent)
            writer.writerow([game, steps, total, average])
            log.flush()
            if game % 10 == 0 or game == games:
                print(f"Game {game}, steps {steps}, last 30 mean {average:.2f}", flush=True)
            if game % 50 == 0 or game == games:
                tmp = directory / "weights.tmp"
                torch.save(online.state_dict(), tmp)
                tmp.replace(directory / "weights.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="New output directory")
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--double", action="store_true", help="Use Double DQN targets")
    parser.add_argument("--seed", type=int, default=595)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    if args.run.exists():
        parser.error("choose a new --run directory to preserve prior results")
    args.run.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    env = Breakout(seed=args.seed)
    try:
        train(env, args.run, args.games, args.double)
    finally:
        env.close()


if __name__ == "__main__":
    main()
