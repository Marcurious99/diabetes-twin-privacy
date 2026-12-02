# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Command line: ``twin-demo [all|sweep|demo|verify]``.

``twin-demo all`` (the default) is the one-command reproduction: it runs the leakage
sweep and the person-held ledger demo on synthetic data with the mock backend, and
writes everything to ``results/``.
"""

import argparse
import json
import os
import shutil

from .backends import CachedBackend, make_backend
from .experiment import summary_markdown, sweep, write_results
from .ledger import Ledger
from .personas import generate_persona
from .pipeline import Config, calibrate, governed_run
from .policy import TIERS, PolicyEngine
from .questionnaire import DEMO_INSTRUMENT, load_instrument
from .twin import OUTPUT_MODES


def _instrument(args):
    return load_instrument(args.instrument) if args.instrument else DEMO_INSTRUMENT


def _load_dotenv(path=".env"):
    """Minimal .env loader (no dependency); never overrides variables already set."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and key and not key.startswith("#"):
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _backend(args):
    inner = make_backend(args.backend)
    if args.backend == "mock":
        return inner
    return CachedBackend(inner, args.cache_dir, args.max_calls, args.dry_run)


def cmd_sweep(args):
    backend = _backend(args)
    tiers = tuple(args.tiers.split(",")) if args.tiers else tuple(TIERS)
    try:
        result = sweep(n_train=args.n_train, n_test=args.n_test, k_max=args.k_max, seed=args.seed,
                       backend=backend, instrument=_instrument(args), tiers=tiers, workers=args.workers)
    finally:
        if isinstance(backend, CachedBackend):
            print(f"[{backend.name}] new calls: {backend.new_calls}, cache hits: {backend.cache_hits}, "
                  f"cache: {backend.path}")
    if args.dry_run:
        n = backend.new_calls
        tokens_in = backend.dry_prompt_chars / 4
        print(f"DRY RUN: {n} new model calls needed; about {tokens_in / 1e6:.2f}M input tokens and "
              f"{n * 45 / 1e6:.2f}M output tokens (rough: 4 characters per token, about 45 output tokens per call).")
        return
    paths = write_results(result, args.out)
    print(summary_markdown(result))
    print("Wrote:", *paths, sep="\n  ")


def cmd_demo(args):
    """One synthetic person, repeated twin runs, a person-held ledger and a withdrawal."""
    out = os.path.join(args.out, "demo")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    ledger = Ledger(os.path.join(out, "ledger.private.jsonl"))
    person = generate_persona(7, seed=args.seed)
    cfg = Config(PolicyEngine(args.tier), _instrument(args), make_backend(args.backend), args.mode, args.budget)
    print(f"Synthetic person {person.id}; tier={args.tier}, mode={args.mode}, budget={args.budget} bits/attribute")
    print("Calibrating the reference adversary and the population bound on separate synthetic people ...")
    cal = calibrate(cfg, n=args.n_train, k_max=args.runs)
    limit = cal.release_limit(args.budget)
    print(f"  release limit for this configuration: {limit} of {cal.k_max} calibrated releases "
          "(runs beyond it are refused before the model is called)")
    for a, b in cal.bounds.items():
        print(f"    {a}: " + " ".join(f"k{k}={v:.2f}" for k, v in b.items()))
    truth = {a: person.record[a] for a in cal.attackers}
    for i in range(args.runs):
        receipt, release = governed_run(person.record, "local-pseudonym-001", cfg, cal, ledger, seed=i)
        if release is None:
            print(f"  run {i + 1}: REFUSED ({receipt['event']}); model not contacted")
            continue
        bits = ledger.entries[-1]["private"]["cumulative_bits"]
        print(f"  run {i + 1}: released; your cumulative bits (private) "
              + ", ".join(f"{a}={b:.2f}" for a, b in bits.items()))
    rejected = sorted({(r['field'], r['reason']) for r in ledger.receipts()[0]["policy"]["rejected"]})
    print("  blocked at input boundary:", ", ".join(f"{f} ({why})" for f, why in rejected))
    ledger.append(*_withdrawal(ledger))
    governed_run(person.record, "local-pseudonym-001", cfg, cal, ledger, seed=99)
    summary = ledger.summary(cal.attackers, truth)
    ledger.export_public(os.path.join(out, "receipts.public.jsonl"))
    with open(os.path.join(out, "ledger_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Ledger summary:", json.dumps(summary, indent=2))
    print(f"Example public receipt:\n{json.dumps(ledger.receipts()[0], indent=2)}")


def _withdrawal(ledger):
    from .receipt import make_receipt

    r = make_receipt(subject_ref="local-pseudonym-001", config="-", policy={"rejected": [], "accepted_categories": []},
                     recipient={}, output={}, leakage={}, released=False, event="withdrawal",
                     prev_hash=ledger.last_hash)
    return r, {}


def cmd_verify(args):
    receipts = []
    with open(args.ledger, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                receipts.append(e.get("receipt", e))
    from .receipt import verify_chain

    problems = verify_chain(receipts)
    print(f"{len(receipts)} receipts; " + ("chain intact" if not problems else "PROBLEMS:\n" + "\n".join(problems)))
    raise SystemExit(1 if problems else 0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="twin-demo", description=__doc__.split("\n")[0])
    ap.add_argument("command", nargs="?", default="all", choices=["all", "sweep", "demo", "verify"])
    ap.add_argument("ledger", nargs="?", help="ledger or receipts file (verify only)")
    ap.add_argument("--backend", default="mock", help="mock | ollama:<model> | openai:<model>")
    ap.add_argument("--instrument", help="path to a locally licensed instrument JSON (never commit it)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--tier", default="standard", choices=list(TIERS))
    ap.add_argument("--mode", default="scores", choices=list(OUTPUT_MODES))
    ap.add_argument("--budget", type=float, default=0.75)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--tiers", help="comma-separated subset of tiers for the sweep, e.g. standard,expanded")
    ap.add_argument("--workers", type=int, default=1, help="parallel model calls (network backends)")
    ap.add_argument("--cache-dir", default="llm_cache", help="cache of raw model outputs (non-mock backends)")
    ap.add_argument("--max-calls", type=int, help="hard cap on NEW model calls; cached ones are free")
    ap.add_argument("--dry-run", action="store_true", help="count calls and tokens without calling the model")
    args = ap.parse_args(argv)
    _load_dotenv()
    if args.command == "verify":
        if not args.ledger:
            ap.error("verify needs a ledger path")
        cmd_verify(args)
    if args.command in ("all", "sweep"):
        cmd_sweep(args)
    if args.command in ("all", "demo"):
        cmd_demo(args)


if __name__ == "__main__":
    main()
