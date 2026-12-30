# eval/ — aggregated scores

Table numbers refer to the TGDK article (release `v1.0-tgdk`).

## Files that reproduce the paper

| File | Paper | Produced by |
|---|---|---|
| `structural_core_by_model.csv` | Table 4, core dataset (Parse, OOPS!, Struct.) | `python3 scripts/structural_table.py --in eval_results/odp_eval --csv eval/structural_core_by_model.csv` |
| `../eval_wop2026/structural_by_model.csv` | Table 4, WOP 2026 dataset | `python3 scripts/structural_table.py --in eval_results_wop2026/odp_eval --csv eval_wop2026/structural_by_model.csv` |
| `structural_core_by_config.csv` | Table 11 (Appendix B), core dataset | same, with `--by-config` |
| `../eval_wop2026/structural_by_config.csv` | Table 11 (Appendix B), WOP 2026 dataset | same, with `--by-config` |
| `functional_scores_paper.csv` | Table 5 | `python3 scripts/functional_score.py --paper --paper-csv eval/functional_scores_paper.csv` |

Notes:

- An output counts as parsed only if it loads as a non-empty RDF graph. The OOPS! score is `max(0, 1 - (important + 2 * critical) / 10)`, averaged over the scanned outputs; the structural score is `0.5 * consistency + 0.5 * OOPS!`.
- The CSVs keep four decimals. The paper rounds exact halves up (0.9125 → 0.913). `structural_table.py` prints with Python's `round()`, which gives 0.912 because 0.9125 is stored as slightly less in binary, so six WOP 2026 cells of Table 11 appear 0.001 lower in its printout. Rounded half up, the CSVs match all 50 cells of Table 11.
- The `n_truncated` column counts records flagged `truncated: true` by the generation script. It is not the "Cut" column of Table 4, which counts the raw responses in which the cut-off detector of `scripts/run_generation.py` finds a cut-off Turtle block; `python3 scripts/cutoff_counts.py` prints that column.
- In the functional score, an unparseable output gets a manual score of 0 (the rule the paper adopts). The CQ verification rate is computed from `cq_verification/cq_alt_results.json`, the per-CQ Yes/No verdicts of GPT-4o-mini written by `scripts/cq_alt_eval.py` on 23 April 2026 (field `details.yesno`; the file also holds two alternative checks that the paper does not use). The rate of an output is its share of CQs answered Yes; the rate in Table 5 is the mean over the outputs that have verdicts. Unparseable outputs were not judged, so the rate of the two Llama rows averages 12 outputs while their mean manual score averages 14.
- Recomputed from the verdicts, Table 5 differs from the published table by rounding: Llama-2-70B's rate is 0.917 (66 Yes of 72 CQs; the published 0.916 averaged per-output rates already rounded to 3 decimals), and the functional scores of Gemini and Llama-2-70B are 0.855 and 0.820 (published 0.854 and 0.819, computed from 3-decimal rates). The ranking does not change.
- Only the Gemini row was verified on scenario CQs (175 of 175). For the Llama-2-70B, GPT-5.4 and Llama-3.1-8B rows, the CQs that GPT-4o-mini judged are the `cqs` field of the structural records, which holds bullets of the prompt instructions (e.g. "Use clear, self-explanatory class and property names.?") instead of the scenario CQs. In addition, the GPT-5.4 `scenario-cq-constraints` ontologies that `cq_alt_eval.py` fetched from GitHub in April 2026 were the 3-byte placeholders mentioned below. `functional_score.py --paper` counts the judged CQs that are scenario CQs (`cqs_from_scenario`) and warns about the other rows. Correct rates for these three rows need a new verification run on the scenario CQs.

## Files kept for provenance, not used for the paper's tables

| File | What it is | Why it differs from the paper |
|---|---|---|
| `odp_eval_ranking.csv`, `odp_eval_results.csv` | Output of `scripts/aggregate_eval.py` (read by `tests/test_aggregate_eval.py`) | Different OOPS! score, `1 / (1 + important + 2 * critical)` averaged over all outputs. Written when 44 GPT-5.4 `ontology.ttl` files were 3-byte placeholders, so GPT-5.4 parses 26 of 70 here instead of 70. |
| `functional_eval_ranking.csv` | Earlier functional ranking | `avg_cq_pass_rate` comes from an offline SPARQL check of the prompt instructions, not from the CQ verification of the paper. Predates the rule that scores unparseable outputs 0. |
| `functional_eval_detail.csv` | Per-ODP superfluous-element counts and manual scores | **Input** of `functional_score.py`; its `numb` / `numbnoscen` columns are the manual annotations behind Table 5. Ignore its `cq_pass_rate` and `functional_score` columns (same SPARQL check as above). |

`python3 scripts/functional_score.py --compare --no-unparseable-rule` checks that the two `functional_eval_*.csv` files still follow from the detail rows.
