"""Tests for the eval's grading and question file. No models are called."""

from pathlib import Path

import pytest

from loremaster.answer import Answer
from loremaster.evaluate import Question, grade, load_questions, share


def answer(text: str, notes: tuple[str, ...] = (), found: bool = True) -> Answer:
    return Answer(text=text, notes=notes, hits=(), found=found)


def test_good_answer_passes() -> None:
    q = Question(
        question="When?", note="harbor", mentions=["ferry", ["dawn", "sunrise"]]
    )
    result = grade(q, answer("The Ferry leaves at sunrise.", ("harbor",)))
    assert result.passed
    assert result.missing == ()


def test_missing_fact_and_wrong_note_fail() -> None:
    q = Question(question="When?", note="harbor", mentions=[["dawn", "sunrise"]])
    result = grade(q, answer("It leaves at noon.", ("other",)))
    assert not result.passed
    assert result.note is False
    assert result.missing == ("dawn / sunrise",)


def test_not_found_question_wants_not_found() -> None:
    q = Question(question="Who is the harbor master?")
    assert grade(q, answer("I couldn't find it.", found=False)).passed
    assert not grade(q, answer("It is Bob.", ("harbor",))).passed


def test_share_skips_unchecked() -> None:
    assert share([True, False, None]) == "1/2 (0.50)"
    assert share([None]) == "n/a"


def test_example_file_loads() -> None:
    questions = load_questions(Path("evals/example.yaml"))
    assert [q.note for q in questions] == ["example-harbor", None]


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "q.yaml"
    path.write_text("- question: Hi?\n  notes: typo\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(path)
