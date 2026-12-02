# twinpriv: measurable privacy for a diabetes-distress digital twin

**Research software. Synthetic data only. Not a medical device, diagnostic or care tool.**

An LLM "digital twin" answers a diabetes-distress questionnaire as a specific young person
would, given that person's profile. That is useful for research, and it is also a privacy
risk: the twin's answers (and especially its free-text explanations) can reveal sensitive
facts about the person to anyone who sees them.

This repository measures how much a twin's released outputs reveal about one person, how
that adds up over repeated releases, and what minimising the input or the output costs
in usefulness. It also keeps a **person-held ledger** so the person can see, and limit,
their cumulative exposure.

## Reproduce everything with one command

Requires [uv](https://docs.astral.sh/uv/). No API key, no paid service, no real data.

```bash
uv run twin-demo
```

It finishes in a few seconds and writes:

| file | content |
|---|---|
| `results/summary.md` | leakage and utility for every input tier × output mode, and how leakage accumulates over releases |
| `results/leakage.csv`, `results/results.json` | all numbers, with seeds and versions |
| `results/demo/receipts.public.jsonl` | value-free, hash-chained privacy receipts for one synthetic person |
| `results/demo/ledger.private.jsonl` | the person-held ledger (private part: per-release attacker likelihoods) |
| `results/demo/ledger_summary.json` | runs, releases, withheld releases, blocked fields, cumulative leakage, withdrawal |

Then run `uv run pytest` for the tests and `uv run twin-demo verify results/demo/receipts.public.jsonl` to check a receipt chain.

## What is being claimed

* **Protected:** sensitive attributes of one person: hypoglycaemia frequency, hospital
  admissions, comorbidity. Direct identifiers and free-text notes never reach the model.
* **Against whom:** an adversary who sees one or more of the twin's released outputs and
  knows the population the twin was built for (attribute inference).
* **For one person:** before each release, the person's ledger computes how far an
  adversary who saw *all* their releases so far would move towards their true value
  (pointwise leakage, in bits). A release that would exceed the person's budget is withheld.
* **Over a lifetime:** the ledger accumulates leakage across releases and configurations;
  withdrawal blocks every later run.
* **Cost in usefulness:** measured as the distance between the twin's score and the
  synthetic person's ground truth for every privacy setting (see `results/summary.md`).

Not claimed: that re-identification is impossible with information outside the system; that
the hash chain proves the software behaved as stated (it detects tampering with the record,
nothing more); or that results with the simulated twin transfer to any real model.

## How it works

```
synthetic persona ──► policy engine ──► twin (model backend) ──► output filter ──► leakage check ──► release / withhold
 (personas.py)        (policy.py)       (twin.py, backends.py)   (twin.py)         (leakage.py)       │
                      blocks identifiers,                         full | redacted |  calibrated         ▼
                      free text, fields                           scores | domain    adversary      receipt (public, value-free)
                      outside the tier                                                               + ledger entry (private)
```

* **Input tiers** (`policy.py`): `minimal`, `standard`, `expanded`. Identifiers and free
  text are prohibited in every tier, enforced by an import-time invariant and a scan of
  the built prompt.
* **Output modes** (`twin.py`): `full` (answers and explanations), `redacted`
  (sensitive terms masked), `scores` (answers only), `domain` (rounded domain scores).
* **Adversary** (`leakage.py`): naive Bayes over release features, with a temperature
  calibrated separately for 1..K releases on held-out personas. Its accuracy gives a
  lower bound on posterior Bayes vulnerability; leakage is reported as multiplicative and
  min-entropy leakage, plus per-person pointwise leakage.
* **Ground truth** (`personas.py`): every synthetic persona has a latent burden per
  domain, so both utility and leakage are measured exactly. The generator's dependencies
  between fields are documented in the module.

## Backends

```bash
uv run twin-demo sweep --backend mock               # default, deterministic, offline
uv run twin-demo sweep --backend ollama:llama3.1:8b # local open-weights model via Ollama
uv sync --extra openai && uv run twin-demo sweep --backend openai:<model-id>   # hosted, needs a key
```

All backends receive only the prompt built from policy-approved fields of synthetic personas.

## Questionnaires

The repository ships an **open demonstration instrument** written for this project. It
is not validated. Licensed instruments (for example the PedsQL(TM) Diabetes Module) are
**never** stored here: if you hold a licence, keep the items in a local JSON file (format
in `questionnaire.py`) and pass `--instrument path/to/file.json`.

## Known limitations

* The default twin is a transparent simulation (`MockBackend`), so current numbers test the
  measurement method, not a real model.
* The naive-Bayes adversary is a lower bound. It does not yet aggregate repeated releases
  well for every attribute (for example hospital admissions from scores only); stronger
  aggregating adversaries are planned.
* Leakage is measured against the synthetic population prior; a real population prior
  may differ.
* Receipts are produced by the system they describe; they are tamper-evident, not
  independently attested.

## Licence

Code and documentation: Apache-2.0 (`LICENSE`, SPDX tags on every file, `REUSE.toml`).
Generated results are not committed; rebuild them with the command above.

## Use of AI tools

Parts of the code and documentation were drafted with an AI coding assistant (Claude,
Anthropic) and reviewed by the author, who is responsible for all content. No personal or
real patient data were given to any AI tool.
