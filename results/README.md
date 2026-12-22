# Running the experiment

From the repository root, install the [runtime dependencies](../requirements.txt). Each training command creates a new output directory. For a quick check, use `--games 1` and a fresh directory. That checks the environment and saving path. Learning begins at step 20,000.

```bash
python -m breakout.train --run runs/dqn
python -m breakout.evaluate --weights runs/dqn/weights.pt --games 100
python -m breakout.train --run runs/double --double
python -m breakout.evaluate --weights runs/double/weights.pt --games 100
```

Training uses CUDA when available and otherwise runs on CPU. Each directory gets a CSV and the latest model weights, replaced every 50 games and at the end. These files support evaluation. Continuing an interrupted training run would also require the optimizer, replay memory and counters. The original cluster run used an NVIDIA A100 MIG slice.

## Settings shared by both runs

| Component | Setting |
| --- | --- |
| Environment | `BreakoutNoFrameskip-v4`, 1–30 random no-ops on a fresh reset |
| Observation | Max of the last two RGB frames, grayscale, resize to 84 × 84, stack four, divide by 255 in the model |
| Convolutions | 32 channels (8 × 8, stride 4), 64 (4 × 4, stride 2), 64 (3 × 3, stride 1) |
| Output | 3,136 features → 512 hidden units → 4 action values. ReLU after each hidden layer |
| Optimization | Adam at 0.0001, smooth L1 loss, discount 0.99 |
| Replay | Uniform samples of 32 from the latest 50,000 transitions |
| Updates | Every 4 decisions from step 20,000. Target copy every 10,000 decisions |
| Exploration | Random action probability falls linearly from 100% to 10% over the first million decisions, then stays at 10% |

A lost life ends the learning target. The target is then the immediate reward. Otherwise the update adds the discounted estimate of the next action’s value. Both runs treated time limits as terminal.

## Where the numbers come from

- [training.csv](training.csv) contains one row per original DQN training game. Steps are cumulative agent decisions. Each reward is the sum of clipped step rewards. The rolling mean includes the current game and up to 29 previous games.
- [evaluation.csv](evaluation.csv) preserves the 100 unclipped scores in order from the original test output. Their sum is 36,920 and the median is 386. The Double DQN row in the project summary comes from a separate completed run and its console output. The included weights and both CSVs belong to the first run.
- [replay-11045.json](replay-11045.json) comes from a separate local replay with the saved weights. Each entry in `score_by_decision` records the cumulative score when it changed. The last change occurred at decision 1,906. The emulator reached its time limit at decision 26,987.
- [breakout.pt](../models/breakout.pt) contains only the 1,686,180 learned parameters exported from the final DQN checkpoint. The original training job used PyTorch 2.11.0, Gymnasium 1.2.2, ALE 0.12.0 and Ray 2.57.0. The public runner implements the preprocessing directly with OpenCV. It also seeds the emulator and action sampler during training, so a new run will follow a different trajectory.

The evaluator makes the initial seeded reset used by the course harness, then starts each scored life with a fresh frame stack. Launch actions on reset are excluded from the score. The same policy can repeat long sequences in this environment. The score distribution describes this specific protocol.

## Rebuild the figures

```bash
python -m pip install matplotlib pillow
python tools/plot.py
python -m tools.preview
python -m unittest discover -s tests
```

The [plot script](../tools/plot.py) recalculates the rolling means from individual training rewards. For the [second figure](../media/test-and-replay.png), it counts games at each score in `evaluation.csv` and plots the score changes from `replay-11045.json` through the time limit.

The preview script uses seed 11045, skips the first 950 decisions and shows every other decision through the 399-point finish of the clip. It pairs the emulator’s RGB screen with the four frames used to choose each action. The agent sees only the grayscale stack. The MP4 shows the first 1,950 decisions at 15 decisions per second, ending shortly after the score reaches 399. It omits the rest of the rally, during which the score stayed flat.

The two update rules follow [Mnih et al., 2015](https://doi.org/10.1038/nature14236) and [van Hasselt, Guez and Silver, 2016](https://arxiv.org/abs/1509.06461).
