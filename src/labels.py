"""Class, vegetable and condition names (class id = 2 x vegetable + condition)."""

# Class id = 2 x species + condition. New species are appended, so older 6-class checkpoints keep their ids.
CLASS_NAMES = [
    "cucumber_fresh", "cucumber_rotten", "potato_fresh",
    "potato_rotten", "tomato_fresh", "tomato_rotten",
    "bellpepper_fresh", "bellpepper_rotten", "carrot_fresh", "carrot_rotten",
    "onion_fresh", "onion_rotten", "sweetpotato_fresh", "sweetpotato_rotten", "greenonion_fresh", "greenonion_rotten",
]
SPECIES_NAMES = ["cucumber", "potato", "tomato", "bellpepper", "carrot", "onion", "sweetpotato", "greenonion"]
# TV-14 (2026-11-29): green onion condition is judged, trained on 68 spoiled + 62 fresh green onion photos collected
# by the user (experiments/vegetable_expansion/greenonion_condition). Preliminary: checked on 35 unseen photos only (final_test/REPORT.md).
# Until TV-13 greenonion_rotten had no training photos and green onions were recognised by kind only.
UNTRAINED_CLASSES: set[str] = set()
NO_CONDITION_SPECIES: set[str] = set()
CONDITION_NAMES = ["fresh", "rotten"]
UNKNOWN_MESSAGE = "학습된 데이터가 아닙니다"
KOREAN = {"cucumber": "오이", "potato": "감자", "tomato": "토마토", "bellpepper": "피망", "carrot": "당근",
          "onion": "양파", "sweetpotato": "고구마", "greenonion": "대파",
          "fresh": "정상", "rotten": "비정상", "not_judged": "상태 판정 안 함"}


def condition_of(index: int) -> str:
    """fresh / rotten for a class id; not_judged for a vegetable whose condition the model was not trained to judge."""
    return "not_judged" if SPECIES_NAMES[index // 2] in NO_CONDITION_SPECIES else CONDITION_NAMES[index % 2]


def check_trained_classes(head: dict) -> None:
    """Refuse a CLIP head whose untrained classes differ from UNTRAINED_CLASSES.

    condition_of() reads NO_CONDITION_SPECIES from this file, not from the checkpoint. A TV-13 head (greenonion_rotten
    untrained, intercept about -52) under TV-14 labels would therefore answer every green onion "fresh". The head's
    untrained_classes is the authority: TV-14's model.pth still carries a stale no_condition_species = ["greenonion"]
    from TV-13, which nothing reads."""
    in_checkpoint = set(head.get("untrained_classes", []))
    if in_checkpoint != UNTRAINED_CLASSES:
        raise ValueError(f"the checkpoint leaves {sorted(in_checkpoint) or 'no class'} untrained but src/labels.py expects "
                         f"{sorted(UNTRAINED_CLASSES) or 'no class'}: this model.pth belongs to another version of the code")
