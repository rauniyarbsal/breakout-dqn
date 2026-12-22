# Learning to play Breakout from pixels

My agent averaged **369.2 points over 100 test games** of Atari Breakout. It learned from screen images and rewards. I never gave it the ball’s coordinates or a rule for where to move the paddle.

[![A Breakout rally alongside the four grayscale frames sent to the network and its chosen action](media/decisions.gif)](https://raw.githubusercontent.com/rauniyarbsal/breakout-dqn/main/media/breakout-399.mp4)

The preview follows the score from **85 to 399** at 2× speed. [Watch from the start at normal speed (2 min 10 sec, MP4)](https://raw.githubusercontent.com/rauniyarbsal/breakout-dqn/main/media/breakout-399.mp4). I recorded this replay locally using the [trained weights](models/breakout.pt) and seed 11045.

Watch the gap on the left. Once the ball gets above the wall, it can hit several bricks before the paddle needs to touch it again. The four images on the right show exactly what the network saw before each move. `NOOP` means the agent leaves the paddle in place.

## What the score hides

The [100 test games](results/evaluation.csv) ended with just four distinct scores. The highest score, **399**, was also the most common. The agent reached it 34 times.

![18 games scored 297, 20 scored 360, 28 scored 386 and 34 scored 399. In a separate replay, the score stayed at 399 from decision 1,906 to 26,987.](media/test-and-replay.png)

The video shows the first 7% of a [separate replay](results/replay-11045.json). By then the agent had already scored all 399 points. It kept the ball in play for another 25,081 decisions after its last point, until the emulator stopped the game. I’d look next at where the ball hits the paddle and how that affects its chances of reaching the remaining bricks.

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

<details>
<summary><strong>Project tree</strong></summary>

```text
breakout-dqn/
├── breakout/
│   ├── env.py              Gymnasium setup and frame processing
│   ├── model.py            Convolutional Q-network
│   ├── train.py            Replay buffer, DQN and Double DQN updates
│   └── evaluate.py         Play games with saved weights
├── models/breakout.pt      Trained DQN weights
├── results/
│   ├── README.md           Settings and reproduction steps
│   ├── training.csv        Clipped rewards for 10,000 games
│   ├── evaluation.csv      Full scores for 100 test games
│   └── replay-11045.json   Score changes in the recorded game
├── media/                  Gameplay video, preview and plots
├── tools/
│   ├── plot.py             Rebuild both figures
│   └── preview.py          Render the gameplay preview
├── tests/test_breakout.py
└── requirements.txt
```

</details>

---

I developed this project as part of my graduate coursework in reinforcement learning at San Diego State University. I trained and evaluated the agent on the SDSU GPU cluster using PyTorch and Gymnasium.
