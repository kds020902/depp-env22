"""The web page (app.py) without Gradio or CLIP: what it shows for each kind of answer, and the Space folder."""

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import app  # noqa: E402
import build_space  # noqa: E402

PHOTO = REPO / "dataset/test/P_fresh/potato_fresh_0201.jpg"


def result(index=2, probability=0.97, unknown=False, held=False, message="", rot_map=None):
    probabilities = torch.full((16,), (1 - probability) / 15)
    probabilities[index] = probability
    return {"index": index, "probability": probability, "unknown": unknown, "held": held, "message": message,
            "probabilities": probabilities, "rot_map": rot_map, "scale": 1.0}


class Fake:
    def __init__(self, r):
        self.r, self.seen = r, []

    def classify(self, photo, hold_back_below):
        self.seen.append((photo.mode, hold_back_below))
        return self.r


def test_a_shown_answer_names_the_vegetable_its_condition_and_the_probability():
    head, bars, heat = app.answer(Fake(result(rot_map=torch.ones(7, 7))), PHOTO)
    assert head == "## 감자 정상\n확률 97%"
    assert list(bars)[0] == "감자 정상" and len(bars) == 5
    assert heat is not None and heat.mode == "RGB"


def test_the_photo_is_opened_as_predict_py_opens_it_and_held_back_below_the_adopted_threshold():
    fake = Fake(result())
    app.answer(fake, PHOTO)
    assert fake.seen == [("RGB", app.HOLD_BACK_BELOW)] and app.HOLD_BACK_BELOW == 0.9


def test_a_held_back_answer_is_not_shown_as_an_answer():
    message = "판단 보류: 가장 가까운 답은 감자 비정상(확률 62%)입니다. 정상인지 상했는지 헷갈립니다."
    head, bars, _ = app.answer(Fake(result(3, 0.62, held=True, message=message)), PHOTO)
    assert head.startswith("## 판단 보류\n가장 가까운 답은 감자 비정상") and bars


def test_a_turned_away_photo_shows_no_class_probabilities_and_no_heat_map():
    r = result(unknown=True, message=f"{app.UNKNOWN_MESSAGE} (고양이로 보입니다.)", rot_map=None)
    assert app.answer(Fake(r), PHOTO) == (f"## {app.UNKNOWN_MESSAGE}\n고양이로 보입니다.", {}, None)


def test_green_onion_has_a_fresh_and_a_spoiled_bar_since_tv14_judges_its_condition():
    bars = app.shown_probabilities(result(15, 0.6))
    assert list(bars)[0] == "대파 비정상" and bars["대파 비정상"] == pytest.approx(0.6)
    assert "대파 상태 판정 안 함" not in bars


def test_no_file_a_file_that_is_no_photo_and_an_oversized_photo_do_not_reach_the_model(tmp_path, monkeypatch):
    fake = Fake(result())
    assert app.answer(fake, None)[0] == "사진을 올려 주세요."
    assert app.answer(fake, REPO / "README.md")[0].startswith("## 판정하지 못했습니다")
    monkeypatch.setattr(app, "MAX_PIXELS", 100)
    assert "너무 큽니다" in app.answer(fake, PHOTO)[0]
    assert fake.seen == []


def test_the_space_folder_has_what_app_py_imports_and_refuses_a_folder_in_use(tmp_path):
    copied = build_space.build(tmp_path / "space")
    assert {"app.py", "web.css", "model.pth", "README.md", "requirements.txt", "src/predict.py", "src/clip_model.py"} <= set(copied)
    imported = {line.split()[1] for name in build_space.SRC + ("../app.py",)
                for line in (REPO / "src" / name).read_text(encoding="utf-8").splitlines()
                if line.startswith(("from ", "import ")) or line.startswith("    from ")
                for line in [line.strip()]}
    local = {p.stem for p in (REPO / "src").glob("*.py")}
    assert imported & local <= {Path(name).stem for name in build_space.SRC}
    with pytest.raises(SystemExit):
        build_space.build(tmp_path / "space")


def test_the_space_installs_the_versions_the_recorded_results_were_made_with():
    pins = lambda path: {l.split("==")[0]: l.split("==")[1] for l in path.read_text(encoding="utf-8").split() if "==" in l}  # noqa: E731
    space, project = pins(REPO / "space/requirements.txt"), pins(REPO / "requirements.txt")
    assert space and all(project[name] == version for name, version in space.items())
    assert {"torch", "torchvision", "Pillow", "numpy", "open_clip_torch"} <= set(space)


def test_unexpected_error_unlocks_photo_and_button():
    """A failed run (also a failed ZeroGPU call) must not leave the page locked: a failure handler re-enables both.
    Builds the real page, so it needs Gradio; the CI job installs no Gradio and skips it (it runs locally / in the Space env)."""
    pytest.importorskip("gradio")
    import app

    class Broken:
        def classify(self, *args, **kwargs):
            raise KeyError("unexpected")

    page = app.build(Broken())
    fns = page.fns.values() if hasattr(page.fns, "values") else page.fns
    failure = [f for f in fns if getattr(f, "trigger_only_on_failure", False)]
    assert len(failure) == 1
    photo, button, message, *_ = failure[0].fn("photo.jpg")
    assert photo["interactive"] is True and button["interactive"] is True
    assert message["value"].startswith("### 판정하지 못했어요") and message["elem_classes"] == ["verdict-other"]


def test_green_onion_answers_carry_no_extra_note_and_no_old_hint(monkeypatch):
    """A green onion answer is the headline only (the user removed the preliminary-check note); the old
    fresh-photo hint is gone too."""
    import numpy as np
    from labels import SPECIES_NAMES

    rotten = SPECIES_NAMES.index("greenonion") * 2 + 1
    monkeypatch.setattr(app, "check_size", lambda path: None)
    monkeypatch.setattr(app, "open_image", lambda path: object())
    base = {"index": rotten, "unknown": False, "held": False, "probability": 0.95, "probabilities": np.zeros(16),
            "message": "", "rot_map": None, "scale": 1.0}
    fake = type("S", (), {"classify": lambda self, photo, hold: base})()
    assert app.answer(fake, "p.jpg")[0] == "## 대파 비정상\n확률 95%"
    assert not hasattr(app, "GREENONION_NOTE") and not hasattr(app, "greenonion_hint")
    assert "greenonion_hint.npz" not in build_space.FILES


def test_a_gif_is_refused_like_other_files_the_page_does_not_take(tmp_path):
    """The page says JPG or PNG: a GIF is refused before the model (Codex review)."""
    from PIL import Image
    gif = tmp_path / "a.gif"
    Image.new("RGB", (8, 8)).save(gif)
    fake = Fake(result())
    head = app.answer(fake, gif)[0]
    assert head.startswith("## 판정하지 못했습니다") and app.READ_FAILED in head and fake.seen == []


def test_a_model_error_is_not_reported_as_an_unreadable_photo():
    """The photo was read but judging failed: the message says so, not 'could not read the file' (Codex review)."""
    class Broken:
        def classify(self, photo, hold_back_below):
            raise RuntimeError("out of memory")

    head = app.answer(Broken(), PHOTO)[0]
    assert app.JUDGE_FAILED in head and app.READ_FAILED not in head


def test_result_card_colour_follows_the_answer():
    """Nielsen #1/#4: fresh, rotten, held and other answers get their own card colour (class on #photo-verdict)."""
    assert app.verdict_state("## 감자 정상\n확률 99%") == "verdict-fresh"
    assert app.verdict_state("## 대파 비정상\n확률 95%") == "verdict-rotten"
    assert app.verdict_state("## 판단 보류\n가장 가까운 답은 감자 비정상") == "verdict-held"
    assert app.verdict_state(f"## {app.UNKNOWN_MESSAGE}\n고양이") == "verdict-other"
    assert app.verdict_state("## 판정하지 못했습니다\nx") == "verdict-other"
    css = (REPO / "web.css").read_text(encoding="utf-8")
    assert all(f"#photo-verdict.{c}" in css for c in ("verdict-fresh", "verdict-rotten", "verdict-held", "verdict-other"))


def test_the_space_folder_has_the_example_photos(tmp_path):
    copied = build_space.build(tmp_path / "space")
    assert all(e in copied for e in app.EXAMPLES)
