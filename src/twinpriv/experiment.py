# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Leakage-utility sweep over input tiers x output modes x number of releases.

For every configuration it reports, per sensitive attribute, the leakage an
attribute-inference adversary achieves from 1..K releases of the same person, and the
utility cost: how far the released total score is from the persona's ground truth.
"""

import csv
import json
import os
import platform
import time
from statistics import mean

from . import __version__
from .backends import Backend, MockBackend
from .leakage import Attacker, evaluate
from .personas import generate_population
from .policy import TIERS, PolicyEngine
from .questionnaire import DEMO_INSTRUMENT, Instrument, score, true_answers
from .schema import SENSITIVE_FIELDS
from .twin import OUTPUT_MODES, make_release, release_total, run_twin


def _raw_outputs(personas, tier, instrument, backend, seeds):
    policy = PolicyEngine(tier)
    out = []
    for p in personas:
        decision = policy.apply(p.record)
        out.append([run_twin(p.record, decision, instrument, backend, "full", seed=s)[1] for s in seeds])
    return out


def sweep(n_train: int = 400, n_test: int = 200, k_max: int = 4, seed: int = 0,
          tiers=tuple(TIERS), modes=OUTPUT_MODES, backend: Backend | None = None,
          instrument: Instrument = DEMO_INSTRUMENT) -> dict:
    backend = backend or MockBackend()
    train = generate_population(n_train, seed=seed + 10_000)
    test = generate_population(n_test, seed=seed)
    truth_total = [score(true_answers(p, instrument), instrument)["total"] for p in test]
    truth_items = [true_answers(p, instrument) for p in test]
    rows = []
    for tier in tiers:
        t0 = time.perf_counter()
        raw_train = _raw_outputs(train, tier, instrument, backend, seeds=range(k_max))
        raw_test = _raw_outputs(test, tier, instrument, backend, seeds=range(100, 100 + k_max))
        sec_per_run = (time.perf_counter() - t0) / (k_max * (n_train + n_test))
        for mode in modes:
            tr_feats = [[make_release(r, instrument, mode).features(instrument) for r in rs] for rs in raw_train]
            test_rel = [[make_release(r, instrument, mode) for r in rs] for rs in raw_test]
            test_feats = [[rel.features(instrument) for rel in rels] for rels in test_rel]
            first = [rels[0] for rels in test_rel]
            mae = mean(abs(release_total(rel, instrument) - t) for rel, t in zip(first, truth_total))
            agree = (None if mode == "domain" else round(mean(
                mean(a == b for a, b in zip(rel.answers, ti)) for rel, ti in zip(first, truth_items)), 4))
            for attr in SENSITIVE_FIELDS:
                att = Attacker().fit(tr_feats, [p.record[attr] for p in train], seed=seed)
                labels = [p.record[attr] for p in test]
                for k in range(1, k_max + 1):
                    m = evaluate(att, [f[:k] for f in test_feats], labels)
                    rows.append({"tier": tier, "mode": mode, "attribute": attr, "releases": k, **m,
                                 "utility_mae_total": round(mae, 3), "item_agreement": agree,
                                 "sec_per_run": round(sec_per_run, 5)})
    meta = {"twinpriv_version": __version__, "backend": backend.describe(), "instrument": instrument.name,
            "n_train": n_train, "n_test": n_test, "k_max": k_max, "seed": seed,
            "python": platform.python_version()}
    return {"meta": meta, "rows": rows}


def write_results(result: dict, out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    rows = result["rows"]
    paths = [os.path.join(out_dir, n) for n in ("leakage.csv", "results.json", "summary.md")]
    with open(paths[0], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(paths[1], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(paths[2], "w", encoding="utf-8") as f:
        f.write(summary_markdown(result))
    return paths


def summary_markdown(result: dict) -> str:
    rows, meta = result["rows"], result["meta"]
    attrs = sorted({r["attribute"] for r in rows})
    k_max = meta["k_max"]
    lines = [f"# Leakage-utility sweep (twinpriv {meta['twinpriv_version']}, backend {meta['backend']['backend']})",
             "", f"Synthetic personas: {meta['n_train']} attacker-training, {meta['n_test']} held-out. Seed {meta['seed']}.",
             "", "## One release: multiplicative Bayes leakage per attribute (1.0 = no leakage)", "",
             "| tier | mode | " + " | ".join(attrs) + " | utility MAE (0-100) | item agreement |",
             "|---|---|" + "---|" * len(attrs) + "---|---|"]
    configs = sorted({(r["tier"], r["mode"]) for r in rows}, key=lambda c: (list(TIERS).index(c[0]), OUTPUT_MODES.index(c[1])))
    pick = {(r["tier"], r["mode"], r["attribute"], r["releases"]): r for r in rows}
    for tier, mode in configs:
        any_row = pick[(tier, mode, attrs[0], 1)]
        lines.append(f"| {tier} | {mode} | " + " | ".join(f"{pick[(tier, mode, a, 1)]['multiplicative_leakage']:.2f}" for a in attrs)
                     + f" | {any_row['utility_mae_total']:.1f} | {any_row['item_agreement'] if any_row['item_agreement'] is not None else '-'} |")
    lines += ["", f"## Accumulation: mean pointwise leakage (bits) after k releases, worst attribute", "",
              "| tier | mode | " + " | ".join(f"k={k}" for k in range(1, k_max + 1)) + " |",
              "|---|---|" + "---|" * k_max]
    for tier, mode in configs:
        vals = [max(pick[(tier, mode, a, k)]["pointwise_bits_mean"] for a in attrs) for k in range(1, k_max + 1)]
        lines.append(f"| {tier} | {mode} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    lines += ["", "Results come from a simulated twin (mock backend) unless the backend says otherwise; "
              "they test the measurement method, not the behaviour of any real model.", ""]
    return "\n".join(lines)
