"""The tomato crop check (decision.needs_crop_check / apply_crop_check) on a hand-made head, and the guard that refuses a
model.pth whose untrained classes disagree with src/labels.py. Fast: no CLIP, no vegetable model."""

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from decision import Answers, apply_crop_check, needs_crop_check  # noqa: E402
from labels import CLASS_NAMES, check_trained_classes  # noqa: E402

FRESH, ROTTEN = CLASS_NAMES.index("tomato_fresh"), CLASS_NAMES.index("tomato_rotten")


def answers(index):
    n = len(index)
    return Answers(probabilities=torch.full((n, 16), 1 / 16), index=torch.tensor(index), probability=torch.full((n,), 0.9),
                   unknown=torch.zeros(n, dtype=torch.bool), switched=torch.zeros(n, dtype=torch.bool),
                   five=torch.full((n, 10), 0.1), five_unknown=torch.zeros(n, dtype=torch.bool))


def checkpoint(threshold=0.5):
    """A CLIP head whose "rotten tomato" share of the two tomato classes is sigmoid(feature 0)."""
    coef = torch.zeros(11, 2)
    coef[ROTTEN, 0] = 1.0
    return {"clip_head": {"coef": coef, "intercept": torch.zeros(11)}, "tomato_crop_check": {"threshold": threshold}}


def crops(*first_features):
    """Five crops for one photo; feature 0 of crop i is first_features[i], the last value repeated for the crops not given."""
    values = list(first_features) + [first_features[-1]] * (5 - len(first_features))
    x = torch.zeros(5, 2)
    x[:, 0] = torch.tensor(values, dtype=torch.float)
    return x


def test_only_fresh_tomatoes_need_the_crop_check():
    a = answers([FRESH, ROTTEN, CLASS_NAMES.index("potato_fresh"), FRESH])
    a.unknown[3] = True
    assert needs_crop_check(a, checkpoint()).tolist() == [True, False, False, False]


def test_no_crop_check_without_the_checkpoint_entry():
    assert not needs_crop_check(answers([FRESH, FRESH]), {"clip_head": {}}).any()


def test_one_rotten_crop_turns_fresh_tomato_rotten_with_that_crops_share():
    a = answers([FRESH, FRESH])
    out = apply_crop_check(a, checkpoint(), torch.stack([crops(3, -3), crops(-3)]), torch.tensor([0, 1]))
    assert out.index.tolist() == [ROTTEN, FRESH]
    assert out.probability[0].item() == pytest.approx(torch.sigmoid(torch.tensor(3.0)).item(), abs=1e-6)
    assert out.probability[1].item() == pytest.approx(0.9)


def test_threshold_is_inclusive_and_set_by_the_checkpoint():
    a = answers([FRESH])
    at_half = apply_crop_check(a, checkpoint(0.5), crops(0).unsqueeze(0), torch.tensor([0]))   # share exactly 0.5
    assert at_half.index.tolist() == [ROTTEN]
    stricter = apply_crop_check(a, checkpoint(0.99), crops(3).unsqueeze(0), torch.tensor([0]))   # share 0.95
    assert stricter.index.tolist() == [FRESH]


def test_crop_check_touches_only_the_listed_rows_and_not_its_input():
    a = answers([FRESH, FRESH])
    out = apply_crop_check(a, checkpoint(), crops(3).unsqueeze(0), torch.tensor([1]))
    assert out.index.tolist() == [FRESH, ROTTEN]
    assert a.index.tolist() == [FRESH, FRESH] and a.probability.tolist() == pytest.approx([0.9, 0.9])
    assert out.probabilities is a.probabilities and out.unknown is a.unknown


def test_no_rows_returns_the_answers_unchanged():
    a = answers([FRESH])
    assert apply_crop_check(a, checkpoint(), torch.zeros(0, 5, 2), torch.tensor([], dtype=torch.long)) is a


def test_the_deployed_model_matches_the_labels():
    head = torch.load(REPO / "model.pth", map_location="cpu", weights_only=False)["new_vegetable_head"]
    check_trained_classes(head)


def test_a_tv13_head_is_refused():
    with pytest.raises(ValueError, match="greenonion_rotten"):
        check_trained_classes({"untrained_classes": ["greenonion_rotten"], "no_condition_species": ["greenonion"]})
