"""Deterministic, verifiable completion reward for the foundation smoke test."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    prompt: str
    answer: int


QUESTIONS = (
    Question("What is 39 minus 27? Reply with just the integer.", 12),
    Question("What is 7 times 8 minus 9? Reply with just the integer.", 47),
    Question("What is the remainder when 47 is divided by 6? Reply with just the integer.", 5),
    Question("What is 16 plus 29 minus 17? Reply with just the integer.", 28),
    Question("How many centimeters are in 1.35 meters? Reply with just the integer.", 135),
    Question("What is 17 times 13? Reply with just the integer.", 221),
)


def verified_answer(question: Question, text: str) -> float:
    """Give one for an exact answer, a quarter for integer format, else zero."""
    answer = text.strip()
    if not re.fullmatch(r"[+-]?[0-9]{1,6}", answer):
        return 0.0
    return 1.0 if int(answer) == question.answer else 0.25
