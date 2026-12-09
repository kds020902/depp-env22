"""The web page of the adopted system (Hugging Face Spaces, Gradio): one photo in, the answer predict.py would give out.

    python app.py            # http://127.0.0.1:7860

The page adds nothing to the decision: a photo is opened with images.open_image() and answered by predict.Classifier, the
same code path as `python src/predict.py`. tools/build_space.py collects the files a Space needs.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from decision import HOLD_BACK_BELOW  # noqa: E402
from images import open_image  # noqa: E402
from labels import KOREAN, SPECIES_NAMES, UNKNOWN_MESSAGE, condition_of  # noqa: E402

MODEL = HERE / "model.pth"
MAX_PIXELS = 40_000_000          # a phone photo is 12-50 MP; larger files are refused before they are decoded in full
MAX_FILE = "20mb"
TITLE = "채소 상태 판별"
HERO = """
<header class="demo-hero">
  <div class="demo-intro">
    <h1>채소 상태 판별</h1>
    <p>사진 한 장으로 채소의 종류와 상태를 확인하세요.</p>
  </div>
  <div class="demo-scope">
    <p>판정 대상</p>
    <ul><li>오이</li><li>감자</li><li>토마토</li><li>피망</li><li>당근</li><li>양파</li><li>고구마</li><li>대파</li></ul>
  </div>
</header>
"""
EMPTY = "### 아직 판정 전이에요..."
READY = "### 사진을 준비했어요\n미리보기를 확인한 뒤 **판정하기**를 눌러 주세요."
WORKING = "### 사진을 판정하고 있어요\n잠시만 기다려 주세요."
FAILED = "### 판정하지 못했어요\n잠시 뒤 **판정하기**를 다시 눌러 주세요."
PENDING_ROW = '<li><span>야채 판정을 해주세요</span><span class="result-placeholder-line"></span><span>N%</span></li>'
PENDING_DETAILS = f'<ul class="result-placeholder-list" role="list">{PENDING_ROW * 4}</ul>'
NO_DETAILS = '<p class="result-detail-message">표시할 확률 정보가 없어요.</p>'
NOTES = f"""
**읽는 법**
- 확률이 {100 * HOLD_BACK_BELOW:g}% 미만이면 답을 확정하지 않고 **판단 보류**로 가장 가까운 답만 알려 줍니다.
- **{UNKNOWN_MESSAGE}** 는 위 여덟 채소의 사진이 아닌 것 같다는 뜻입니다.
- 빨간 부분은 모델이 상했다고 본 곳입니다(7×7칸 단위의 대략적인 위치). 오이 · 감자 · 토마토 · 피망 · 당근에만 나옵니다.

**한계**
- 인터넷 사진으로 학습한 학생 프로젝트입니다. 직접 찍은 사진에서는 정확도가 다를 수 있습니다.
- 썩은 고구마를 정상으로, 흙 묻은 정상 감자를 상했다고 답하는 경우가 있습니다.
- 먹어도 되는지를 판단해 주지 않습니다. 상태는 직접 확인하세요.
- 업로드한 사진은 따로 저장하지 않습니다.
"""


def class_label(index: int) -> str:
    return f"{KOREAN[SPECIES_NAMES[index // 2]]} {KOREAN[condition_of(index)]}"


def shown_probabilities(r: dict, top: int = 5) -> dict[str, float]:
    """Class probabilities for the bar list; none for a photo that was turned away. Each class has its own bar."""
    if r["unknown"]:
        return {}
    shares: dict[str, float] = {}
    for index, p in enumerate(r["probabilities"].tolist()):
        shares[class_label(index)] = shares.get(class_label(index), 0.0) + p
    return dict(sorted(shares.items(), key=lambda item: -item[1])[:top])


class Card(Enum):
    """The colour of the result card. The value is the CSS class on #photo-verdict (web.css): the only list of them."""
    FRESH = "verdict-fresh"
    ROTTEN = "verdict-rotten"
    HELD = "verdict-held"
    OTHER = "verdict-other"      # turned away, refused, failed, nothing uploaded


@dataclass(frozen=True)
class Answer:
    """What the page shows for one run. A message-only answer is Answer(text): no bars, no heat map, neutral card."""
    text: str
    bars: dict[str, float] = field(default_factory=dict)
    heat: Any = None             # PIL image or None
    card: Card = Card.OTHER


class Refused(Exception):
    """The uploaded file is not judged; str(error) is the sentence the visitor reads. Neither OSError nor ValueError,
    so nothing else is mistaken for it."""


ACCEPTED_FORMATS = {"JPEG", "MPO", "PNG"}   # what the page says it takes; Pillow names a multi-picture phone JPG "MPO"
NOT_JUDGED = "## 판정하지 못했습니다"
READ_FAILED = "사진 파일을 읽지 못했습니다. JPG나 PNG 사진을 올려 주세요."
JUDGE_FAILED = "사진은 읽었지만 판정 중에 문제가 생겼습니다. 잠시 뒤 다시 시도해 주세요."


def too_large(size: tuple[int, int] | None = None) -> str:
    shown = f"({size[0]}×{size[1]})" if size else ""
    return f"사진이 너무 큽니다{shown}. 더 작은 사진을 올려 주세요."


def read_photo(path: str | Path):
    """The photo as predict.py opens it (images.open_image), or Refused: a format the page does not take or too many
    pixels (checked from the header, before decoding), or a file that is not a readable photo."""
    from PIL import Image
    try:
        with Image.open(path) as image:      # reads the header only
            if image.format not in ACCEPTED_FORMATS:
                raise Refused(READ_FAILED)
            if image.width * image.height > MAX_PIXELS:
                raise Refused(too_large(image.size))
        return open_image(path)
    except Image.DecompressionBombError:     # Pillow refuses before giving the size; not an OSError/ValueError
        raise Refused(too_large()) from None
    except (OSError, ValueError):
        raise Refused(READ_FAILED) from None


def verdict(r: dict) -> tuple[str, Card]:
    """Headline and card colour for predict.Classifier.classify()'s result, decided in the same branch."""
    if r["unknown"]:
        return f"## {UNKNOWN_MESSAGE}\n{r['message'][len(UNKNOWN_MESSAGE):].strip(' ()')}", Card.OTHER
    if r["held"]:
        title, _, advice = r["message"].partition(": ")
        return f"## {title}\n{advice}", Card.HELD
    card = {"fresh": Card.FRESH, "rotten": Card.ROTTEN}.get(condition_of(r["index"]), Card.OTHER)
    return f"## {class_label(r['index'])}\n확률 {100 * r['probability']:.0f}%", card


def answer(system, path: str | Path | None, hold_back_below: float = HOLD_BACK_BELOW) -> Answer:
    """What the page shows for one uploaded file. Never raises for a bad file or a failing model."""
    if not path:
        return Answer("사진을 올려 주세요.")
    try:
        photo = read_photo(path)
    except Refused as refused:
        return Answer(f"{NOT_JUDGED}\n{refused}")
    try:                                 # the model: the photo was read, judging it failed (Codex review)
        r = system.classify(photo, hold_back_below)
    except (OSError, ValueError, RuntimeError):
        return Answer(f"{NOT_JUDGED}\n{JUDGE_FAILED}")
    heat = None
    if r["rot_map"] is not None:
        from networks import rot_map_overlay
        heat = rot_map_overlay(photo, r["rot_map"], r["scale"], side_by_side=False)
    text, card = verdict(r)
    return Answer(text, shown_probabilities(r), heat, card)


EXAMPLES = ["examples/cucumber_fresh.jpg", "examples/cucumber_rotten.jpg", "examples/tomato_rotten.jpg"]   # CC0 test photos


def on_zero_gpu(fn):
    """A ZeroGPU Space (free accounts can host up to 2) runs the functions marked @spaces.GPU. The model stays on the CPU,
    so the answer is the same as predict.py. Where the `spaces` package is absent (this PC, CPU Spaces) fn is unchanged."""
    try:
        import spaces
    except ImportError:
        return fn
    return spaces.GPU(duration=20)(fn)


def build(system):
    import gradio as gr

    def clear_details():
        return (gr.update(value=PENDING_DETAILS, visible=True),
                gr.update(value={}, visible=False), gr.update(value=None, visible=False))

    def photo_changed(path):
        return gr.update(interactive=bool(path)), gr.update(value=READY if path else EMPTY, elem_classes=[]), *clear_details()

    def start():
        return gr.update(interactive=False), gr.update(interactive=False), gr.update(value=WORKING, elem_classes=[]), *clear_details()

    def run(path):
        a = answer(system, path)
        return (gr.update(interactive=True), gr.update(interactive=bool(path)),
                gr.update(value=a.text, elem_classes=[a.card.value]),
                gr.update(value=NO_DETAILS, visible=not a.bars),
                gr.update(value=a.bars, visible=bool(a.bars)),
                gr.update(value=a.heat, visible=a.heat is not None))

    def recover(path):
        """An unexpected error (also a failed ZeroGPU call) must not leave the photo input and the button locked."""
        return gr.update(interactive=True), gr.update(interactive=bool(path)), gr.update(value=FAILED, elem_classes=[Card.OTHER.value]), *clear_details()

    with gr.Blocks(title=TITLE, delete_cache=(600, 600)) as page:   # uploads are temporary files, cleaned up periodically
        gr.HTML(HERO, elem_id="demo-top")
        with gr.Row(elem_id="demo-workspace", equal_height=True):
            with gr.Column(elem_id="upload-panel", min_width=300):
                gr.Markdown("## 사진 올리기\n채소 하나만 밝은 곳에서 가까이 찍어 주세요.")
                photo = gr.Image(type="filepath", image_mode=None, label="채소 사진", show_label=False, height=280,
                                 sources=["upload", "clipboard", "webcam"], elem_id="photo-input")
                gr.Markdown("JPG 또는 PNG · 최대 20MB", elem_id="file-hint")
                button = gr.Button("판정하기", variant="primary", interactive=False, elem_id="analyse-photo")
                examples = [str(HERE / e) for e in EXAMPLES if (HERE / e).exists()]
                if examples:
                    gr.Examples(examples, inputs=photo, label="예시 사진으로 해 보기", elem_id="photo-examples")
            with gr.Column(elem_id="result-panel", min_width=300):
                gr.Markdown("## 판정 결과")
                verdict = gr.Markdown(EMPTY, elem_id="photo-verdict")
                with gr.Column(elem_id="result-details"):
                    gr.Markdown("### 판정 상세 보기", elem_id="result-details-title")
                    empty_details = gr.HTML(PENDING_DETAILS, elem_id="result-placeholder")
                    bars = gr.Label(label="가까운 답", num_top_classes=5, visible=False)
                    heat = gr.Image(label="상한 곳 보기", height=220, interactive=False, visible=False)
        gr.Markdown("먹어도 되는지는 사진 판정만으로 알 수 없어요. 상태를 직접 확인하세요.", elem_id="food-note")
        with gr.Accordion("판정 기준과 한계", open=False, elem_id="demo-guide"):
            gr.Markdown(NOTES)

        result_components = [button, verdict, empty_details, bars, heat]
        photo.change(photo_changed, photo, result_components, queue=False, show_progress="hidden", api_visibility="private")
        button.click(start, outputs=[photo, *result_components], queue=False, show_progress="hidden",
                     api_visibility="private").then(on_zero_gpu(run), photo, [photo, *result_components], show_progress="minimal"
                     ).failure(recover, photo, [photo, *result_components], queue=False, show_progress="hidden", api_visibility="private")
    return page


def main():
    import torch
    from predict import Classifier
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))   # the free Space has 2 CPU cores
    system = Classifier(MODEL, torch.device("cpu"))
    build(system).queue(max_size=20, default_concurrency_limit=1).launch(
        max_file_size=MAX_FILE, css=(HERE / "web.css").read_text(encoding="utf-8"), footer_links=["gradio"],
    )


if __name__ == "__main__":
    main()
