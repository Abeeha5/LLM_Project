"""The A2 prompt must be the A1 Baseline B prompt (mmcqa_baseline_b.ipynb cell 5), image condition."""
import a2_common as C
from conftest import exec_a1_cell5


class EchoProcessor:
    """Stands in for the processor: apply_chat_template returns the messages it was given."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is True
        return msgs


def test_strings_identical_to_a1_cell5():
    ns = exec_a1_cell5(EchoProcessor())
    assert C.SYSTEM == ns["SYSTEM"]
    assert C.LANG_NAME == ns["LANG_NAME"]
    for t in C.TRACKS:
        assert C.instruction(t) == ns["instruction"](t, "image")


def test_messages_identical_to_a1_cell5():
    ns = exec_a1_cell5(EchoProcessor())
    q = "What is shown in the photo, and where is it?"
    for t in C.TRACKS:
        assert C.build_messages(object(), q, t) == ns["build_prompt"](q, t, "image")


def test_rendered_prompt_identical_to_a1(train_processor):
    ns = exec_a1_cell5(train_processor)
    q = "ما اسم هذا الطبق؟"
    for t in C.TRACKS:
        msgs = C.build_messages(object(), q, t)
        assert C.prompt_text(train_processor, msgs) == ns["build_prompt"](q, t, "image")


def test_image_required():
    import pytest

    with pytest.raises(ValueError):
        C.build_messages(None, "q", "en")
