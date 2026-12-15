"""A small eval: ask the bot a list of questions and check its answers.

Unit tests check that the code does what it should with fake models. This
checks how good the real answers are: it runs each question through the real
search and the real answer model (the same path as `/lore ask`), then grades
the reply with three simple checks:

- found:    the bot answered from the notes when it should, and said "not
            found" when the vault doesn't cover the question.
- note:     the note that holds the answer is listed under the answer.
- mentions: the answer contains the key facts (words or phrases) you expect.

A question passes when all its checks pass. The scores at the end are the
share of questions passing each check. They say nothing about whether an
answer adds facts that aren't in the notes: read the printed answers for that.

Questions live in a YAML file (see evals/example.yaml). Real questions contain
vault text, so keep them in a gitignored file such as evals/questions.local.yaml:

    docker compose run --rm app python -m loremaster.evaluate evals/questions.local.yaml
"""

import argparse
import logging
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from loremaster.answer import Answer, Answerer, OllamaChat, load_guidance
from loremaster.config import ConfigError, load_config
from loremaster.index import IndexStore, OllamaEmbedder
from loremaster.retrieve import Retriever
from loremaster.wiki import make_wiki


class Question(BaseModel):
    """One eval question, as written in the YAML file."""

    model_config = ConfigDict(extra="forbid")  # a typo'd key is an error

    question: str
    # The note (file name without .md) that answers it, or None when the vault
    # doesn't cover it and the bot should say "not found".
    note: str | None = None
    # Facts the answer must contain, ignoring case. An item that is a list
    # passes if any one of its alternatives appears ("2 months" or "two months").
    mentions: list[str | list[str]] = []


@dataclass(frozen=True)
class Result:
    """How one answer did. Each check is True, False, or None (not checked)."""

    found: bool
    note: bool | None
    mentions: bool | None
    missing: tuple[str, ...]  # the `mentions` items not in the answer

    @property
    def passed(self) -> bool:
        return self.found and self.note is not False and self.mentions is not False


def grade(q: Question, answer: Answer) -> Result:
    """Grade one answer. Pure: no models involved, so it is easy to test."""
    if q.note is None:
        # The vault can't answer this: the only check is that the bot said so.
        return Result(found=not answer.found, note=None, mentions=None, missing=())
    text = answer.text.lower()
    missing: list[str] = []
    for item in q.mentions:
        alternatives = [item] if isinstance(item, str) else item
        if not any(alt.lower() in text for alt in alternatives):
            missing.append(" / ".join(alternatives))
    return Result(
        found=answer.found,
        note=q.note in answer.notes,
        mentions=not missing if q.mentions else None,
        missing=tuple(missing),
    )


def load_questions(path: Path) -> list[Question]:
    """Read and validate the questions file: a YAML list of questions."""
    data = YAML(typ="safe", pure=True).load(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a YAML list of questions")
    return [Question.model_validate(item) for item in data]


def share(results: list[bool | None]) -> str:
    """'passed/checked (fraction)', skipping questions the check didn't apply to."""
    checked = [r for r in results if r is not None]
    if not checked:
        return "n/a"
    return f"{sum(checked)}/{len(checked)} ({sum(checked) / len(checked):.2f})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m loremaster.evaluate",
        description="Run eval questions through the real search and answer model.",
    )
    parser.add_argument("questions", type=Path, help="YAML file of questions")
    parser.add_argument("--config", type=Path, default=Path("lorebot.yaml"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    try:
        questions = load_questions(args.questions)
        config = load_config(args.config)
    except (OSError, YAMLError, ValueError, ValidationError, ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    if not config.index_path.is_file():
        print(f"no index at {config.index_path}; build one first", file=sys.stderr)
        return 1

    embedder = OllamaEmbedder(config.models.embedding)
    results: list[Result] = []
    seconds: list[float] = []
    with IndexStore(config.index_path, None) as store:
        answerer = Answerer(
            Retriever(store, embedder, config.models.query_prefix),
            OllamaChat(config.models.answer),
            load_guidance(config.vault_path, config.guidance_note),
            min_score=config.retrieval.min_score,
            canon=config.canon,
            wiki=make_wiki(config, embedder),
        )
        for i, q in enumerate(questions, start=1):
            answer = answerer.answer(q.question)
            result = grade(q, answer)
            results.append(result)
            seconds.append(answer.seconds)
            print(f"[{i}] {'PASS' if result.passed else 'FAIL'}  {q.question}")
            print(f"    answer: {answer.text}")
            print(f"    notes:  {', '.join(answer.notes) or '(none)'}")
            if not result.passed:
                expected = q.note or "(not found)"
                print(f"    expected note: {expected}")
                if result.missing:
                    print(f"    missing: {', '.join(result.missing)}")
            print(f"    {answer.seconds:.1f}s\n")

    print(f"passed:   {share([r.passed for r in results])}")
    print(f"found:    {share([r.found for r in results])}")
    print(f"note:     {share([r.note for r in results])}")
    print(f"mentions: {share([r.mentions for r in results])}")
    print(
        f"time:     median {statistics.median(seconds):.1f}s, worst {max(seconds):.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
