# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""One governed twin run: withdrawal check -> release limit -> policy -> twin -> receipt.

The release decision must not depend on the person's data. If it did (for example
"withhold when THIS output reveals too much about THIS person"), then the public fact
"released / withheld" would itself leak information about the person. So:

* Before serving anyone, ``calibrate`` measures on a separate synthetic population how
  pointwise leakage grows with the number of releases k, and records the 95th
  percentile per attribute.
* The release limit is the largest k whose 95th percentile stays within the budget for
  every sensitive attribute. It depends only on the configuration, never on the person.
* A run beyond the limit is refused BEFORE the model is called, so the model never sees
  the input either.
* The person's own pointwise leakage is still computed after each release and kept in
  the private part of their ledger, so they can see their actual exposure.
"""

import math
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

BOUND_QUANTILE = 0.95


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


@dataclass
class Calibration:
    attackers: dict[str, Attacker]
    bounds: dict[str, dict[int, float]]  # attribute -> k -> 95th percentile of pointwise bits
    k_max: int

    def release_limit(self, budget_bits: float) -> int:
        """Largest k <= k_max whose population bound is within budget for every attribute."""
        limit = 0
        for k in range(1, self.k_max + 1):
            if all(self.bounds[a][k] <= budget_bits for a in self.bounds):
                limit = k
            else:
                break
        return limit


def _features(cfg: Config, population, releases: int, seed_offset: int = 0) -> list[list[set]]:
    out = []
    for p in population:
        decision = cfg.policy.apply(p.record)
        out.append([run_twin(p.record, decision, cfg.instrument, cfg.backend, cfg.mode, seed=seed_offset + r)[0]
                    .features(cfg.instrument) for r in range(releases)])
    return out


def calibrate(cfg: Config, n: int = 400, seed: int = 10_000, k_max: int = 10) -> Calibration:
    """Trains the reference adversary and measures the population leakage bound.

    Two synthetic populations from seed ranges no evaluated person comes from: one to
    train the adversary, a second of the same size to measure the bound on people the
    adversary has not seen. The bound is made non-decreasing in k (a running maximum),
    because an adversary holding k releases can always ignore some of them.
    """
    train = generate_population(n, seed=seed)
    bound_pop = generate_population(n, seed=seed + 1)
    train_feats = _features(cfg, train, k_max)
    bound_feats = _features(cfg, bound_pop, k_max, seed_offset=1000)
    attackers, bounds = {}, {}
    for a in SENSITIVE_FIELDS:
        att = Attacker().fit(train_feats, [p.record[a] for p in train], seed=seed)
        attackers[a], bounds[a] = att, {}
        running = -math.inf
        for k in range(1, k_max + 1):
            bits = sorted(cumulative_bits(att, att.loglik_sum(f[:k]), k, p.record[a])
                          for f, p in zip(bound_feats, bound_pop))
            running = max(running, bits[min(len(bits) - 1, math.ceil(BOUND_QUANTILE * len(bits)) - 1)])
            bounds[a][k] = running
    return Calibration(attackers, bounds, k_max)


def governed_run(record: dict, subject_ref: str, cfg: Config, cal: Calibration,
                 ledger: Ledger, seed: int = 0) -> tuple[dict, Release | None]:
    """Runs the twin for one person. Returns (receipt, release or None if refused)."""
    recipient = {"component": "twin-model", **cfg.backend.describe()}
    limit = cal.release_limit(cfg.budget_bits)
    k = ledger.released_count + 1  # this would be the person's k-th release
    gate = {"method": f"population-p{round(100 * BOUND_QUANTILE)}-bound", "budget_bits_per_attribute": cfg.budget_bits,
            "release_limit": limit, "release_index": k}

    def refuse(event: str) -> tuple[dict, None]:
        receipt = make_receipt(subject_ref=subject_ref, config=cfg.id, policy={"rejected": [], "accepted_categories": []},
                               recipient={**recipient, "contacted": False}, output={"mode": cfg.mode},
                               leakage=gate, released=False, event=event, prev_hash=ledger.last_hash)
        ledger.append(receipt)
        return receipt, None

    # Both checks depend only on the ledger's public history and the configuration.
    if ledger.withdrawn:
        return refuse("refused_withdrawn")
    if k > limit:
        return refuse("refused_limit")

    t0 = time.perf_counter()
    decision = cfg.policy.apply(record)
    release, _raw = run_twin(record, decision, cfg.instrument, cfg.backend, cfg.mode, seed=seed)
    feats = release.features(cfg.instrument)

    # Person-held measurement: how far an adversary with all k releases moves toward the
    # person's true values. Private; it does not influence any public field.
    loglik, cumulative = {}, {}
    for a, att in cal.attackers.items():
        loglik[a] = att.loglik(feats)
        past = ledger.cumulative_loglik(a)
        merged = {v: past.get(v, 0.0) + ll for v, ll in loglik[a].items()}
        cumulative[a] = cumulative_bits(att, merged, k, record[a])

    receipt = make_receipt(
        subject_ref=subject_ref,
        config=cfg.id,
        policy=decision.public(),
        recipient={**recipient, "contacted": True},
        output={"mode": cfg.mode, "items": len(cfg.instrument.items), "redactions": release.redactions},
        leakage={**gate, "adversary": "naive-bayes-attribute-inference", "targets": sorted(cal.attackers)},
        released=True,
        prev_hash=ledger.last_hash,
    )
    ledger.append(receipt, {"loglik": loglik, "cumulative_bits": {a: round(b, 4) for a, b in cumulative.items()},
                            "runtime_ms": round(1000 * (time.perf_counter() - t0), 1)})
    return receipt, release


def default_config(tier: str = "standard", mode: str = "full", budget_bits: float = 1.0) -> Config:
    from .questionnaire import DEMO_INSTRUMENT

    return Config(PolicyEngine(tier), DEMO_INSTRUMENT, MockBackend(), mode, budget_bits)
