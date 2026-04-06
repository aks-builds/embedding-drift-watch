import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

from simulate_drift import perturb_text


def test_perturb_text_reverses_word_order():
    assert perturb_text("one two three") == "three two one"


def test_perturb_text_empty_string():
    assert perturb_text("") == ""
