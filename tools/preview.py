"""Visualize the emulator and the exact tensor used for each decision."""

from pathlib import Path

import torch
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from breakout.env import Breakout
from breakout.model import DQN

FONTS = Path(get_data_path()) / "fonts" / "ttf"
TITLE = ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), 19)
LABEL = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 15)


def draw(rgb, state, action):
    canvas = Image.new("RGB", (780, 508), "#111923")
    pen = ImageDraw.Draw(canvas)
    title, label = TITLE, LABEL
    pen.text((24, 15), "Breakout", font=title, fill="white")
    pen.text((394, 15), "What the network sees", font=title, fill="white")
    canvas.paste(Image.fromarray(rgb).resize((320, 420), Image.Resampling.NEAREST), (24, 53))
    for i, frame in enumerate(state):
        x = 394 + (i % 2) * 186
        y = 53 + (i // 2) * 201
        canvas.paste(Image.fromarray(frame).resize((168, 168), Image.Resampling.NEAREST),
                     (x, y))
        pen.text((x, y + 171), ["t − 3", "t − 2", "t − 1", "t  /  current"][i],
                 font=label, fill="#bdcbd7")
    pen.text((394, 458), "Selected action", font=label, fill="#bdcbd7")
    pen.text((532, 454), action, font=title, fill="#72e4cf")
    return canvas


def main():
    torch.set_num_threads(1)
    model = DQN().eval()
    model.load_state_dict(torch.load("models/breakout.pt", map_location="cpu",
                                     weights_only=True))
    env = Breakout(seed=11045)
    frames = []
    score = 0
    try:
        env.reset_life()
        state = env.reset_life()
        ale = env.env.unwrapped.ale
        names = env.env.unwrapped.get_action_meanings()
        for step in range(1950):
            action = model.act(state)
            # Show every other decision at 15 fps for a double-speed preview.
            if step >= 950 and step % 2 == 0:
                frame = draw(ale.getScreenRGB(), state, names[action])
                frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))
            state, reward, terminal, truncated = env.step(action)
            score += reward
            if truncated or env.game_over:
                raise RuntimeError("The replay ended before the selected clip finished.")
            if terminal:
                state = env.reset_life()
    finally:
        env.close()
    if score != 399:
        raise RuntimeError(f"Expected the 399-point replay, got {score:g}.")
    delays = [60 if i % 3 == 1 else 70 for i in range(len(frames))]
    delays[-1] = 2000  # Hold the final score before looping.
    frames[0].save(Path("media/decisions.gif"), save_all=True, append_images=frames[1:],
                   loop=0, duration=delays, optimize=True)


if __name__ == "__main__":
    main()
