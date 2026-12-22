# Learning to play Breakout from pixels

My agent averaged **369.2 points over 100 test games** of Atari Breakout. It learned from screen images and rewards. I never gave it the ball’s coordinates or a rule for where to move the paddle.

[![A Breakout rally alongside the four grayscale frames sent to the network and its chosen action](media/decisions.gif)](https://raw.githubusercontent.com/rauniyarbsal/breakout-dqn/main/media/breakout-399.mp4)

**[Watch the run to 399 points (2 min 10 sec, MP4)](https://raw.githubusercontent.com/rauniyarbsal/breakout-dqn/main/media/breakout-399.mp4)** · Recorded locally with the [trained weights](models/breakout.pt) and seed 11045.

Watch the gap on the left. Once the ball gets above the wall, it can hit several bricks before the paddle needs to touch it again. The four images on the right show exactly what the network saw before each move. `NOOP` means the agent leaves the paddle in place.

## What the score hides

The agent scored **399** in 34 games. When I looked at the [full test log](results/evaluation.csv), I found only four distinct scores.

| Score | 297 | 360 | 386 | 399 |
| --- | ---: | ---: | ---: | ---: |
| Games | 18 | 20 | 28 | 34 |

I replayed a 399-point game to see where the agent got stuck. It earned its last points at decision 1,906 and kept playing until the emulator cut it off at decision 26,987. The paddle could keep the ball in play for a long time without clearing the remaining bricks. That’s the behavior I’d investigate next.

## Try the checkpoint

The [PyTorch model](breakout/model.py) is included, so you can run a game on a CPU. From a clone of this repository, use Python 3.13 in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m breakout.evaluate --seed 11045
```

The command prints the score, number of decisions, and how the game ended. To run the original 100-game protocol, use `python -m breakout.evaluate --games 100`. It starts at seed 11037, takes the highest-valued action each time, and allows up to five lives per game. The emulator can end a game earlier. Scores can vary across systems.

## How the agent learned

A single image shows the ball’s position. Four in sequence also show its direction. I stacked four 84 × 84 grayscale frames and trained a convolutional network to estimate the future reward of each action — wait, fire, move right, or move left.

I kept the last 50,000 transitions and sampled 32 at random for each update. A second network supplied the next-state values. Copying the learned weights into it every 10,000 decisions kept the learning target fixed between copies.

![Mean clipped training reward over the last 30 games, rising sharply around game 3,000 and peaking at 69.8 in game 8,503](media/learning-curve.png)

The biggest change was in how long the agent stayed in play. The first 1,000 games took **166,325 decisions**. The last 1,000 took **1,447,443**. Each decision repeats an action for up to four emulator frames.

The curve and the scoreboard use different units. During training, every positive step counted as +1, even when a brick was worth several points. The test counted the full score. [Training data](results/training.csv) · [Plot script](tools/plot.py)

## A second experiment

I changed how the agent values its next move. In DQN the target network both picks and scores the next action. In Double DQN the online network picks the action and the target network scores it. The difference is visible in [the update code](breakout/train.py).

| Run | Games trained | Decisions | Mean test score | Best test score |
| --- | ---: | ---: | ---: | ---: |
| DQN | 10,000 | 10,589,378 | 369.2 | 399 |
| Double DQN | 10,000 | 1,685,896 | 1.7 | 5 |

I kept the first model. The second run ended games much sooner and collected about one sixth as much experience. With one run per method and unequal numbers of decisions, I can’t isolate the effect of the update rule. For another comparison, I’d fix the number of decisions and repeat each run with several seeds.

[Training commands, settings and evaluation details](results/README.md)

---

I built the agent and CNN for CS654 at San Diego State University. This repository packages that work with a standalone runner for the [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment). The original course harness produced the reported scores.
