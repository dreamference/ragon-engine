"""group_shares() of double_layers.py stops at key groups that are not the best ones. No model; needs the tool's own
packages (torch, transformers 5.27.1), so it is run by hand and is no CTest:

    python3 -m pytest tests/tools/flash_next/test_double_layers.py"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from double_layers import group_shares  # noqa: E402


def shares(scores, chosen):
    """The last of 12 tokens reads three groups, with these scores, and chose two; the ones before it chose rightly."""
    want = [[-1, -1]] * 3 + [[0, -1]] * 4 + [[0, 1]] * 4 + [chosen]
    return group_shares([torch.tensor([scores] * 12)], torch.tensor(want))[-1].tolist()


@pytest.mark.parametrize("scores, chosen", [([3., 2., 1.], [0, 2]), ([3., 2., 1.], [1, 2]), ([1., 3., 2.], [0, 1])])
def test_a_better_group_left_out_is_rejected(scores, chosen):
    with pytest.raises(AssertionError, match="token 11: not the file's groups"):
        shares(scores, chosen)


@pytest.mark.parametrize("scores, chosen, expected", [
    ([4., 2., 1.], [0, 1], [0.5, 0., -0.25]), ([1., 2., 4.], [1, 2], [-0.25, 0., 0.5]),
    ([4., 2., 2.], [0, 2], [0.5, 0., 0.])], ids=["first", "last", "tie"])
def test_the_best_groups_are_accepted(scores, chosen, expected):
    assert shares(scores, chosen) == expected
