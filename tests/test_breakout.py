import unittest
from pathlib import Path

import numpy as np
import torch

from breakout.env import Breakout
from breakout.model import DQN
from breakout.train import targets


class BreakoutTests(unittest.TestCase):
    def test_action_selection_and_terminal_mask(self):
        # Online prefers action 1, while target assigns more value to action 0.
        def online(_):
            return torch.tensor([[1., 4.], [1., 4.]])

        def target(_):
            return torch.tensor([[8., 2.], [8., 2.]])

        args = (online, target, None, torch.tensor([1., -1.]), torch.tensor([False, True]))
        torch.testing.assert_close(targets(*args, double=False), torch.tensor([8.92, -1.]))
        torch.testing.assert_close(targets(*args, double=True), torch.tensor([2.98, -1.]))

    def test_checkpoint_plays_breakout(self):
        path = Path(__file__).resolve().parents[1] / "models" / "breakout.pt"
        model = DQN().eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        env = Breakout(seed=11037)
        self.addCleanup(env.close)
        state = env.reset_life()
        self.assertEqual(state.shape, (4, 84, 84))
        self.assertEqual(state.dtype, np.uint8)
        values = model(torch.from_numpy(state[None]))
        self.assertEqual(values.shape, (1, 4))
        self.assertTrue(torch.isfinite(values).all())
        after, *_ = env.step(model.act(state))
        np.testing.assert_array_equal(after[:-1], state[1:])


if __name__ == "__main__":
    unittest.main()
