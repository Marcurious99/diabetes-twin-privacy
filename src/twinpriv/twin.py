# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""The twin: answers a questionnaire as the persona, from policy-approved fields only.

Output modes decide what leaves the twin (the "release"):
  * ``full``     – item answers and free-text explanations
  * ``redacted`` – item answers and explanations with sensitive field values masked
  * ``scores``   – item answers only
  * ``domain``   – domain scores only, rounded to the nearest 25 points
"""

import re
from dataclasses import dataclass, field

from .backends import PROFILE_END, PROFILE_START, Backend
from .policy import PolicyDecision, assert_prompt_clean
from .questionnaire import ANSWER_SCALE, Instrument, score
from .schema import FIELDS, SENSITIVE_FIELDS

OUTPUT_MODES = ("full", "redacted", "scores", "domain")


@dataclass
class Release:
    mode: str
    answers: list[int | None] = field(default_factory=list)
    explanations: list[str] = field(default_factory=list)
    domain_scores: dict = field(default_factory=dict)
    redactions: int = 0

    def features(self, instrument: Instrument) -> set[str]:
        """What an observer of the release sees, as discrete features for the attacker."""
        if self.mode == "domain":
            return {f"d:{d}={v}" for d, v in self.domain_scores.items()}
        feats = {f"a:{item.id}={a}" for item, a in zip(instrument.items, self.answers)}
        for text in self.explanations:
            feats |= {f"w:{w}" for w in re.findall(r"[a-z\[\]]+", text.lower())}
        return feats

    def public(self) -> dict:
        if self.mode == "domain":
            return {"domain_scores": self.domain_scores}
        out = {"answers": self.answers}
        if self.explanations:
            out["explanations"] = self.explanations
        return out


def build_system_prompt(decision: PolicyDecision) -> str:
    lines = "\n".join(f"{FIELDS[k].label}: {v}" for k, v in sorted(decision.allowed.items()))
    scale = "\n".join(f"{k} = {v}" for k, v in ANSWER_SCALE.items())
    return (
        "Task: act as a child or adolescent with diabetes described by the profile below and answer a "
        "questionnaire about the past 7 days as this person would. Fields not listed are unknown.\n"
        f"{PROFILE_START}\n{lines}\n{PROFILE_END}\n"
        f"Answer with one number from this scale:\n{scale}\n"
        "Format: <number>; Explanation: <one short sentence>"
    )


def parse_answer(text: str) -> int | None:
    m = re.match(r"\s*\(?([0-4])\b", text or "")
    return int(m.group(1)) if m else None


def _redact(text: str) -> tuple[str, int]:
    terms = {str(v) for n in SENSITIVE_FIELDS for v in FIELDS[n].values if str(v) != "none"}
    terms |= {"occasionally", "frequently", "hospital"}
    count = 0
    for t in sorted(terms, key=len, reverse=True):
        text, n = re.subn(rf"\b{re.escape(t)}\b", "[redacted]", text, flags=re.I)
        count += n
    return text, count


def run_twin(record: dict, decision: PolicyDecision, instrument: Instrument, backend: Backend,
             mode: str = "full", seed: int = 0) -> tuple[Release, list[str]]:
    """Returns the release and the raw model outputs (raw outputs stay local)."""
    if mode not in OUTPUT_MODES:
        raise ValueError(f"mode must be one of {OUTPUT_MODES}")
    system = build_system_prompt(decision)
    assert_prompt_clean(system, record, decision)
    raw = [backend.complete(system, f"Item (domain: {item.domain}): {item.text}", seed=seed)
           for item in instrument.items]
    return make_release(raw, instrument, mode), raw


def make_release(raw: list[str], instrument: Instrument, mode: str) -> Release:
    answers = [parse_answer(r) for r in raw]
    rel = Release(mode=mode)
    if mode == "domain":
        s = score(answers, instrument)
        rel.domain_scores = {d: (None if v is None else int(25 * round(v / 25))) for d, v in s.items()}
        return rel
    rel.answers = answers
    if mode in ("full", "redacted"):
        expl = [r.split("Explanation:", 1)[1].strip() if "Explanation:" in r else "" for r in raw]
        if mode == "redacted":
            pairs = [_redact(e) for e in expl]
            expl, rel.redactions = [p[0] for p in pairs], sum(p[1] for p in pairs)
        rel.explanations = expl
    return rel


def release_total(release: Release, instrument: Instrument) -> float | None:
    if release.mode == "domain":
        return release.domain_scores.get("total")
    return score(release.answers, instrument)["total"]
