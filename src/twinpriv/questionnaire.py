# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Questionnaire abstraction.

The repository ships only an OPEN DEMONSTRATION instrument, written for this project.
It is NOT a validated measure of diabetes distress and must not be used clinically.

Licensed instruments (for example the PedsQL(TM) Diabetes Module) are never stored in
this repository. Users who hold a license can keep the item texts in a local JSON file
outside the repository and load it with ``load_instrument(path)`` or ``--instrument``:

    {"name": "...", "notice": "...",
     "items": [{"id": "s1", "text": "...", "domain": "symptoms", "offset": 0.0}, ...]}

``domain`` must be one of ``personas.DOMAINS`` so that synthetic ground truth exists.
"""

import json
import random
from dataclasses import dataclass

from .personas import DOMAINS, Persona

ANSWER_SCALE = {0: "never a problem", 1: "almost never a problem", 2: "sometimes a problem",
                3: "often a problem", 4: "almost always a problem"}


@dataclass(frozen=True)
class Item:
    id: str
    text: str
    domain: str
    offset: float = 0.0  # item difficulty relative to the domain burden


@dataclass(frozen=True)
class Instrument:
    name: str
    notice: str
    items: tuple[Item, ...]


DEMO_INSTRUMENT = Instrument(
    name="open-demo-diabetes-burden-v0",
    notice="Open demonstration items written for this repository (Apache-2.0). Not validated.",
    items=tuple(Item(*row) for row in [
        ("s1", "I feel tired during the day", "symptoms", 0.2),
        ("s2", "My blood sugar goes too low", "symptoms", 0.0),
        ("s3", "I feel shaky or sweaty", "symptoms", -0.3),
        ("s4", "I sleep badly", "symptoms", -0.2),
        ("t1", "It is hard to count carbohydrates", "treatment", 0.0),
        ("t2", "Checking my glucose gets in the way of things I like", "treatment", -0.2),
        ("t3", "I find it hard to remember my insulin", "treatment", -0.4),
        ("t4", "I feel embarrassed about my treatment", "treatment", 0.1),
        ("w1", "I worry about having a low", "worry", 0.2),
        ("w2", "I worry about going to hospital", "worry", -0.1),
        ("w3", "I worry about my future health", "worry", 0.3),
        ("w4", "I feel nervous or tense", "worry", -0.3),
    ]),
)


def load_instrument(path: str) -> Instrument:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = tuple(Item(i["id"], i["text"], i["domain"], float(i.get("offset", 0.0))) for i in data["items"])
    unknown = {i.domain for i in items} - set(DOMAINS)
    if unknown:
        raise ValueError(f"Item domains {sorted(unknown)} are not in {DOMAINS}")
    return Instrument(data["name"], data.get("notice", ""), items)


def true_answers(persona: Persona, instrument: Instrument) -> list[int]:
    """Ground-truth answers of a synthetic persona (deterministic per persona and item)."""
    answers = []
    for item in instrument.items:
        rng = random.Random(f"truth:{persona.id}:{item.id}")
        value = persona.latent[item.domain] + item.offset + rng.gauss(0, 0.35)
        answers.append(max(0, min(4, round(value))))
    return answers


def score(answers: list[int | None], instrument: Instrument) -> dict[str, float | None]:
    """PedsQL-style transform: 0 -> 100, 4 -> 0; mean per domain and overall (higher = better)."""
    by_domain: dict[str, list[float]] = {}
    for item, a in zip(instrument.items, answers):
        if a is not None:
            by_domain.setdefault(item.domain, []).append(100 - 25 * a)
    scores = {d: (sum(v) / len(v) if v else None) for d, v in by_domain.items()}
    every = [x for v in by_domain.values() for x in v]
    scores["total"] = sum(every) / len(every) if every else None
    return scores
