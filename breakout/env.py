"""Breakout preprocessing and life boundaries used in the course evaluation."""

from collections import deque

import ale_py
import cv2
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)


def grayscale(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)


class Breakout:
    def __init__(self, seed=None):
        self.env = gym.make("BreakoutNoFrameskip-v4")
        self.frames = deque(maxlen=4)
        self.game_over = True
        self.lives = 0
        self.seed = seed
        self.action_space = self.env.action_space
        if seed is not None:
            self.action_space.seed(seed)

    def _repeat(self, action):
        # Max over the final pair of RGB frames to retain flickering objects.
        recent = deque(maxlen=2)
        total = 0.0
        for _ in range(4):
            obs, reward, ended, truncated, _ = self.env.step(action)
            recent.append(obs)
            total += reward
            if ended or truncated:
                break
        self.game_over = ended or truncated
        return np.maximum(recent[0], recent[-1]), total, truncated

    def reset_life(self):
        if self.game_over:
            self.env.reset(seed=self.seed)
            self.seed = None  # Continue the same random sequence across games.
            noops = self.env.unwrapped.np_random.integers(1, 31)
            for _ in range(noops):
                self.env.step(0)
        else:
            self._repeat(0)
        # Launch the ball, then move right. Reset actions are unscored.
        self._repeat(1)
        rgb, _, _ = self._repeat(2)
        self.lives = self.env.unwrapped.ale.lives()
        self.frames.extend([grayscale(rgb)] * 4)
        return np.stack(self.frames)

    def step(self, action):
        rgb, score, truncated = self._repeat(action)
        lives = self.env.unwrapped.ale.lives()
        terminal = self.game_over or lives < self.lives
        self.lives = lives
        self.frames.append(grayscale(rgb))
        return np.stack(self.frames), score, terminal, truncated

    def close(self):
        self.env.close()
