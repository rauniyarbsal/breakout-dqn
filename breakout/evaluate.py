"""Evaluate greedy actions under the original five-life scoring protocol."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .env import Breakout
from .model import DQN


def play(env, model):
    score = 0.0
    steps = 0
    for life in range(1, 6):
        state = env.reset_life()
        while True:
            state, reward, terminal, truncated = env.step(model.act(state))
            score += reward
            steps += 1
            if truncated:
                return score, steps, life, True
            if terminal:
                break
    return score, steps, life, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/breakout.pt"))
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=11037)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")

    torch.set_num_threads(1)
    model = DQN()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    env = Breakout(seed=args.seed)
    scores = []
    try:
        # The original evaluator makes a seeded reset before the first scored life.
        env.reset_life()
        for game in range(1, args.games + 1):
            score, steps, lives, truncated = play(env, model)
            scores.append(score)
            end = "time limit" if truncated else "five lives"
            print(f"Game {game}: {score:g} points, {steps} steps, {lives} lives ({end})",
                  flush=True)
    finally:
        env.close()
    print(f"Mean {mean(scores):.2f} | Best {max(scores):g}")


if __name__ == "__main__":
    main()
