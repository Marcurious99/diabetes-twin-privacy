# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""One governed twin run: policy -> twin -> leakage check -> release decision -> receipt."""

import time
from dataclasses import dataclass

from . import __version__
from .backends import Backend, MockBackend
from .ledger import Ledger, cumulative_bits
from .leakage import Attacker
from .personas import generate_population
from .policy import PolicyEngine
from .questionnaire import Instrument
from .receipt import config_id, make_receipt
from .schema import SENSITIVE_FIELDS
from .twin import Release, run_twin


@dataclass
class Config:
    policy: PolicyEngine
    instrument: Instrument
    backend: Backend
    mode: str = "full"
    budget_bits: float = 1.0  # per sensitive attribute, cumulative over a lifetime

    @property
    def id(self) -> str:
        return config_id({"code": __version__}, self.policy.describe(), self.backend.describe(),
                         {"instrument": self.instrument.name, "items": [i.id for i in self.instrument.items]},
                         {"mode": self.mode, "budget_bits": self.budget_bits})


def calibrate(cfg: Config, n: int = 400, seed: int = 10_000, releases: int = 4) -> dict[str, Attacker]:
    """Trains the reference adversary for this configuration on a synthetic population.

    The calibration population uses a different seed range from any evaluation set.
    """
    people, population = [], generate_population(n, seed=seed)
    for p in population:
        decision = cfg.policy.apply(p.record)
        people.append([run_twin(p.record, decision, cfg.instrument, cfg.backend, cfg.mode, seed=r)[0]
                       .features(cfg.instrument) for r in range(releases)])
    return {a: Attacker().fit(people, [p.record[a] for p in population], seed=seed) for a in SENSITIVE_FIELDS}


def governed_run(record: dict, subject_ref: str, cfg: Config, attackers: dict[str, Attacker],
                 ledger: Ledger, seed: int = 0) -> tuple[dict, Release | None]:
    """Runs the twin for one person. Returns (receipt, release or None if withheld)."""
    recipient = {"component": "twin-model", **cfg.backend.describe()}
    if ledger.withdrawn:
        receipt = make_receipt(subject_ref=subject_ref, config=cfg.id, policy={"rejected": [], "accepted_categories": []},
                               recipient=recipient, output={"mode": cfg.mode}, leakage={}, released=False,
                               event="refused_withdrawn", prev_hash=ledger.last_hash)
        ledger.append(receipt)
        return receipt, None

    t0 = time.perf_counter()
    decision = cfg.policy.apply(record)
    release, _raw = run_twin(record, decision, cfg.instrument, cfg.backend, cfg.mode, seed=seed)
    feats = release.features(cfg.instrument)

    loglik, cumulative = {}, {}
    k = ledger.released_count + 1  # releases an adversary would hold if this one goes out
    for a, att in attackers.items():
        loglik[a] = att.loglik(feats)
        past = ledger.cumulative_loglik(a)
        merged = {v: past.get(v, 0.0) + ll for v, ll in loglik[a].items()}
        cumulative[a] = cumulative_bits(att, merged, k, record[a])
    within = all(b <= cfg.budget_bits for b in cumulative.values())

    receipt = make_receipt(
        subject_ref=subject_ref,
        config=cfg.id,
        policy=decision.public(),
        recipient=recipient,
        output={"mode": cfg.mode, "items": len(cfg.instrument.items), "redactions": release.redactions},
        # Public part: only the fact that a calibrated measurement ran and its verdict.
        # The per-attribute numbers are person-held (private part of the ledger entry).
        leakage={"adversary": "naive-bayes-attribute-inference", "targets": sorted(attackers),
                 "budget_bits_per_attribute": cfg.budget_bits, "within_budget": within},
        released=within,
        prev_hash=ledger.last_hash,
    )
    ledger.append(receipt, {"loglik": loglik, "cumulative_bits": {a: round(b, 4) for a, b in cumulative.items()},
                            "runtime_ms": round(1000 * (time.perf_counter() - t0), 1)})
    return receipt, (release if within else None)


def default_config(tier: str = "standard", mode: str = "full", budget_bits: float = 1.0) -> Config:
    from .questionnaire import DEMO_INSTRUMENT

    return Config(PolicyEngine(tier), DEMO_INSTRUMENT, MockBackend(), mode, budget_bits)
