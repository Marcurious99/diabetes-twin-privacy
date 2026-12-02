# Leakage-utility sweep (twinpriv 0.1.0, backend gpt-6-luna)

Synthetic personas: 120 attacker-training, 80 held-out. Seed 0.

## One release: multiplicative Bayes leakage per attribute (1.0 = no leakage)

| tier | mode | comorbidity | hospital_admissions | hypo_frequency | utility MAE (0-100) | item agreement |
|---|---|---|---|---|---|---|
| standard | full | 1.00 | 1.54 | 1.02 | 8.8 | 0.4531 |
| standard | redacted | 1.00 | 1.46 | 1.02 | 8.8 | 0.4531 |
| standard | scores | 1.00 | 1.50 | 1.11 | 8.8 | 0.4531 |
| standard | domain | 1.00 | 1.24 | 1.11 | 10.5 | - |
| expanded | full | 1.00 | 2.27 | 2.16 | 6.9 | 0.4719 |
| expanded | redacted | 1.00 | 2.27 | 2.16 | 6.9 | 0.4719 |
| expanded | scores | 1.00 | 2.45 | 2.16 | 6.9 | 0.4719 |
| expanded | domain | 1.00 | 1.43 | 1.70 | 10.2 | - |

## Accumulation: mean pointwise leakage (bits) after k releases, worst attribute

| tier | mode | k=1 | k=2 |
|---|---|---|---|
| standard | full | 0.04 | 0.03 |
| standard | redacted | 0.04 | 0.02 |
| standard | scores | 0.03 | 0.01 |
| standard | domain | 0.02 | 0.00 |
| expanded | full | 1.48 | 1.49 |
| expanded | redacted | 1.48 | 1.49 |
| expanded | scores | 1.48 | 1.49 |
| expanded | domain | 0.59 | 0.67 |

Unparseable answers: expanded 0.0%, standard 0.0%.

Real model: gpt-6-luna. Small samples give wide confidence intervals; treat these as pilot results. Raw outputs are cached in llm_cache/ so the analysis re-runs without an API key.
