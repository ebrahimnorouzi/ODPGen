# ODPGen — Generating Ontology Design Patterns with Large Language Models

This repository accompanies the article *Generating Ontology Design Patterns with LLMs: An Empirical Evaluation on Recently Published Patterns* by Anna Sofia Lippolis, Ebrahim Norouzi, Andrea Giovanni Nuzzolese, Harald Sack and Aldo Gangemi. It contains the code, data and intermediate artefacts needed to reproduce the experiments: generation, the structural and functional evaluations, an LLM-as-a-judge pipeline, and the analysis of the user-based evaluation collected through a companion online platform. The article refers to release **`v1.0-tgdk`** of this repository (see [Release v1.0-tgdk](#release-v10-tgdk)).

The study uses two datasets: the **core dataset** (14 items from ODP papers of WOP 2023–2025 and SemDH 2026, `data/scenarios/pattern_scenarios.json`) and the **WOP 2026 dataset** (8 items from the WOP 2026 papers, `data/scenarios/pattern_scenarios_wop2026.json`). All four evaluations are applied to the core dataset; the structural and LLM-as-a-judge evaluations also to the WOP 2026 dataset.

The companion **ODP evaluation platform**, which hosted the questionnaires shown to experts, students and ODP authors, is released at <https://github.com/ebrahimnorouzi/odp-platform>. The deployments used in the study were <http://odp.ise.fiz-karlsruhe.de/evaluate?s=z9IJcI1hs2vzhg> (experts) and <http://odp.ise.fiz-karlsruhe.de/evaluate?s=zT_6wILobV_nug> (students). Pseudonymised CSV exports from the platform are in `odp-platform-results/`, except those of the ODP authors, which are not released (an ODP author can be identified from the ODP they rated).

---

## Release v1.0-tgdk

This release fixes the state of the repository that the article describes. Compared with the earlier state of the main branch:

- **GPT-5.4 outputs.** `outputs/gpt-5.4/` holds the original generations again (March 2026, 1,024-token cap), the outputs the article evaluates. The 33 reruns with a 16,384-token cap (September 2026), which had replaced some of them, are kept in `outputs_gpt54_reruns_16k/` and are not used in the article; its README explains the difference.
- **Score tables.** `eval/` gains CSVs that reproduce Tables 4, 5 and 11 of the article. `eval/README.md` says which files reproduce the article and which are older files kept for provenance. `eval_judge_results/README.md` does the same for the judge results.
- **Scripts for the other tables.** `scripts/judge_tables.py` prints Tables 6 and 7, `scripts/cutoff_counts.py` the "Cut" column of Table 4, and `odp-platform-results/analyze_user_eval.py --external-only` the numbers of Tables 8 (column "α, external"), 9, 10 and 12.
- **ODP-author responses.** The three `odp-platform-results/author_*-responses.csv` files are removed, so the analyses that need them (the ODP authors' own results and the sensitivity analysis that adds their six extra ratings) can no longer be rerun from the release.

---

## Repository layout

```text
ODPGen/
├── data/
│   ├── odp.csv                           # surveyed WOP papers (2023–2026) and inclusion notes
│   ├── scenarios/
│   │   ├── pattern_scenarios.json        # core dataset: 14 items (scenarios + CQs)
│   │   ├── pattern_scenarios_wop2026.json  # WOP 2026 dataset: 8 items (see below)
│   │   ├── cq_signatures.json            # CQ signatures used by offline CQ verification
│   │   └── cq_audit_report.json          # audit of CQ authenticity (scripts/audit_cqs.py)
│   ├── ground_truth/                     # reference ODPs + per-scenario fetch status
│   └── ontologies_retrived/              # reference ODPs recovered by hand
├── prompts/                              # the five prompting configurations
├── scripts/
│   ├── run_generation.py                 # main generation entry point
│   ├── download_ground_truth.py          # one-shot reference-ontology fetcher
│   ├── structural_table.py               # structural scores per LLM / configuration (Tables 4, 11)
│   ├── functional_score.py               # functional scores (Table 5)
│   ├── cq_alt_eval.py                    # GPT-4o-mini CQ verification behind Table 5 (eval/cq_verification/)
│   ├── judge_tables.py                   # judge scores per LLM / configuration (Tables 6, 7)
│   ├── cutoff_counts.py                  # cut-off responses per LLM ("Cut" column of Table 4)
│   ├── aggregate_eval.py                 # writes eval/odp_eval_*.csv (older score; see eval/README.md)
│   ├── eval_local.py                     # offline evaluation of the local tree
│   ├── evaluate_outputs.py               # legacy structural + functional driver
│   ├── odp_structural.py                 # offline connectivity measure, not the article's structural score (see Tests)
│   ├── recover_outputs.py                # repairs truncated/broken generations
│   ├── audit_artifacts.py, audit_cqs.py  # corpus and CQ audits
│   ├── render_prompt.py, curate_odp_window.py
│   └── eval/                             # parsing, OOPS!, similarity, rdf utils
├── batch_evaluate.py                     # scorer; `--local-root` evaluates outputs/
├── run_all_experiments.sh                # generation + local evaluation driver
├── outputs/{model}/{config}/{scenario_id}/   # generated ODPs, core dataset (420 outputs)
├── outputs_gpt54_reruns_16k/             # 33 GPT-5.4 reruns at 16,384 tokens (not used in the paper)
├── eval/                                 # aggregate scores (see eval/README.md)
├── eval_results/odp_eval/                # per-artefact records (+ manual evaluation)
├── eval_local/, eval_local_post/         # scripts/eval_local.py output (before/after recovery)
├── eval_connectivity/                    # odp_structural.py report per output (see Tests)
├── results/{model}/{config}/             # legacy per-instance evaluation JSON
├── eval_judge/                           # LLM-as-a-Judge pipeline
├── eval_judge_results/                   # judge outputs, core dataset (see its README.md)
├── outputs_wop2026/, eval_results_wop2026/, eval_judge_results_wop2026/, eval_wop2026/
│                                         # WOP 2026 dataset: ODPs, structural records, judge, tables
├── odp-platform-results/                 # user evaluation: pseudonymised exports + analysis
│   ├── expert-evaluation-responses.csv, us-responses.csv, students-responses.csv
│   ├── analyze_user_eval.py              # Likert, Wilcoxon, Krippendorff's α, per item (--external-only: Tables 8–10, 12)
│   ├── analyze_author_eval.py            # ODP-author assessment (needs the unreleased author files)
│   ├── analyze_students_eval.py          # student report (supplementary/)
│   ├── theme_analysis.py                 # thematic tagging of free-text comments
│   └── run.sh                            # one-shot runner
├── supplementary/student_odp_platform.pdf  # detailed student results
├── tests/                                # pytest suite for parsing and evaluation
├── audit_report.json, recovery_report.json,
│   truncated_cells.txt, remaining_cells.txt  # provenance of the truncation audit and recovery
├── requirements.txt, requirements_judge.txt
├── LICENSE, CITATION.cff
```

---

## From the paper to the files

Table and section numbers refer to the article as submitted (release `v1.0-tgdk`).

| Paper | Source in this repository | How to regenerate |
| --- | --- | --- |
| Table 1 (datasets) | `data/odp.csv`, `data/scenarios/pattern_scenarios.json`, `data/scenarios/pattern_scenarios_wop2026.json` | — |
| Table 4 (structural evaluation, both datasets) | records in `eval_results/odp_eval/` and `eval_results_wop2026/odp_eval/`; tables in `eval/structural_core_by_model.csv` and `eval_wop2026/structural_by_model.csv`; for the Cut column the raw responses in `outputs/` and `outputs_wop2026/` | `python3 scripts/structural_table.py --in eval_results/odp_eval` (and `--in eval_results_wop2026/odp_eval`); the Cut column: `python3 scripts/cutoff_counts.py` |
| Table 11 (Appendix B, structural evaluation by configuration) | `eval/structural_core_by_config.csv`, `eval_wop2026/structural_by_config.csv` | the same, with `--by-config` |
| Table 5 (functional evaluation) | `eval/functional_scores_paper.csv`; superfluous-element annotations in `eval/functional_eval_detail.csv` (from `eval_results/odp_eval/bigscience_bloomz-7b1/manualeval.csv`); per-CQ GPT-4o-mini verdicts in `eval/cq_verification/cq_alt_results.json` | `python3 scripts/functional_score.py --paper` |
| Tables 6–7 (LLM-as-a-judge evaluation) | `eval_judge_results/gpt-4o/single_summary.csv`, `eval_judge_results_wop2026/gpt-4o/single_summary.csv` | `python3 scripts/judge_tables.py` (`--csv DIR` also writes both tables as CSV). `python -m eval_judge.aggregate_results` writes `aggregated/by_model.csv` and `by_config.csv`, which include BLOOMZ-7B1 and round binary floats, so they differ from Tables 6–7 in places |
| Tables 8–10 and 12 (user-based evaluation: 19 external experts; students in Table 10) | `odp-platform-results/expert-evaluation-responses.csv`; for Table 10 also the judge scores above and `students-responses.csv` | `python3 odp-platform-results/analyze_user_eval.py --external-only` prints them and writes the tables with the suffix `_external`; without the flag, the script pools more evaluators (see step 5) |
| Student results | `odp-platform-results/students-responses.csv`, `supplementary/student_odp_platform.pdf` | `python3 odp-platform-results/analyze_students_eval.py` |
| Recurring issues in comments (Discussion) | `odp-platform-results/expert-evaluation-responses.csv`, `students-responses.csv` | `python3 odp-platform-results/theme_analysis.py` (its lexicon; the article counts the comments of the external experts and students only) |
| Generated ODPs and prompts | `outputs/`, `outputs_wop2026/`, `prompts/` | `scripts/run_generation.py` |

Two analyses use files that are not released and cannot be rerun from this repository: the ODP authors' own results and the sensitivity analysis that adds their six extra ratings (column "α, all 134" of Table 8).

**Structural scores.** `scripts/structural_table.py` computes the structural score from the per-output records: an output counts as parsed only if it loads as a non-empty RDF graph; the consistency score is the share of all outputs that parse and pass the OWL-RL check; the OOPS! score of an output is `max(0, 1 − (important + 2 · critical) / 10)`, averaged over the scanned outputs; the structural score is `0.5 · consistency + 0.5 · OOPS!`. Every output that parses also passes the OWL-RL check, so the parse and consistency rates coincide. The script reproduces the Parse, OOPS! and Struct. columns of Table 4 and every cell of Table 11 (the paper rounds exact halves up, so six cells that the script prints as, e.g., 0.912 read 0.913 in the paper). The "Cut" column of Table 4 counts the raw responses in which the cut-off detector of `scripts/run_generation.py` (`truncation_signals`) finds an unclosed code block or a dropped incomplete final statement; `python3 scripts/cutoff_counts.py` prints these counts per LLM for both datasets (`--by-config`: per configuration). `eval_results_gpt54_released/` scores the GPT-5.4 outputs as the repository held them before this release (37 originals and the 33 reruns); the article does not use it. `scripts/aggregate_eval.py` writes a different OOPS! score, `1 / (1 + important + 2 · critical)`, which the article does not use.

**Functional scores.** `scripts/functional_score.py` implements the formula of the article: superfluous penalty `1.0 · numbnoscen + 0.3 · (numb − numbnoscen)`, manual score `1 / (1 + 0.5 · penalty)`, or 0 for an output that does not parse; functional score `0.5 · mean manual score + 0.5 · CQ verification rate`. The rate is computed from the per-CQ Yes/No verdicts of `gpt-4o-mini` in `eval/cq_verification/cq_alt_results.json` (written by `scripts/cq_alt_eval.py` on 23 April 2026): the share of CQs answered Yes per output, averaged over the outputs that have verdicts (unparseable outputs were not judged). `--paper` prints Table 5 and `--paper-csv` writes it; `pytest tests/test_functional_score.py` checks it against the published table. The recomputed table differs from the published one by 0.001 in three cells, and for three of the four rows the verdicts are not about scenario CQs; see `eval/README.md`. `--compare --no-unparseable-rule` checks the older `eval/functional_eval_*.csv` files, whose `cq_pass_rate` column comes from an offline SPARQL check, not from the CQ verification of the article.

---

## Models

| Role | Model (as named in `outputs/`) |
| --- | --- |
| Open generators | `bigscience/bloomz-7b1`, `meta-llama/Llama-2-70b-chat-hf`, `meta-llama/Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3` |
| Proprietary reference generators | `gemini-3.1-pro-preview`, `gpt-5.4` |
| CQ verification | `gpt-4o-mini` |
| LLM judge | `gpt-4o` (GPT-5.4, from the same provider, is not judged) |

---

## Installation

```bash
# Generation + automatic structural / functional evaluation
pip install -r requirements.txt

# Optional: LLM-as-a-Judge dependencies
pip install -r requirements_judge.txt
```

API keys are read from a `.env` file (a template is provided in `.env.sample`). The relevant variables are `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and `HF_TOKEN`, depending on the models used.

---

## Reproducing the experiments

### 1. Prepare the reference ontologies

```bash
python3 scripts/download_ground_truth.py
```

This populates `data/ground_truth/` with the reference ontologies referenced from `pattern_scenarios.json`. It only needs to be run once.

### 2. Generate ODPs

The generation script supports OpenAI, Google Gemini, and any Hugging Face causal LM. The five prompting configurations (`cq-only`, `scenario-only`, `scenario-cq`, `scenario-cq-reasoning`, `scenario-cq-constraints`) are selected with `--config`.

```bash
# Example: GPT
python3 scripts/run_generation.py \
    --backend openai --model gpt-5.4 \
    --config scenario-cq --temperature 0 \
    --fix-common-turtle-issues

# Example: open-source via Hugging Face
python3 scripts/run_generation.py \
    --backend huggingface --model meta-llama/Llama-3.1-8B-Instruct \
    --config scenario-only --temperature 0 \
    --fix-common-turtle-issues

# 70B model with 4-bit quantisation
python3 scripts/run_generation.py \
    --backend huggingface --model meta-llama/Llama-2-70b-chat-hf \
    --config cq-only --temperature 0 \
    --quantize 4bit --fix-common-turtle-issues
```

A `--dry-run` flag renders the prompts without calling any model, useful for inspecting the inputs.

### 3. Automatic structural and functional evaluation

**From `outputs/` to a scored CSV, offline, in one command:**

```bash
python3 batch_evaluate.py --local-root outputs --out odp_eval
```

This walks `outputs/**/ontology.ttl` **on disk**, runs OWL-RL consistency checks via `owlrl` and offline CQ verification (SEV), and writes:

| File | Contents |
| --- | --- |
| `odp_eval/{model}/{config}/{id}.json` | the full per-artefact record |
| `odp_eval/summary.csv` | one row per artefact |
| `odp_eval/aggregate.csv` | one row per (model, config) |
| `odp_eval/run_manifest.json` | corpus size, status counts, truncation split, refused network calls |

`--local-root` is the path to use. Without it, `batch_evaluate.py` enumerates the corpus over the GitHub API (`https://api.github.com/repos/.../git/trees/<branch>`) and fetches every file from `raw.githubusercontent.com`. That remote path still works, but it can only ever see what is committed on the remote branch, so **an output you have just generated, recovered, or regenerated in your working tree cannot be scored through it.** The local path also makes the run offline: a socket guard is armed for its duration and the number of refused connections is printed (it should be `0`).

A second, independent offline driver cross-checks the same tree:

```bash
python3 scripts/eval_local.py --outputs outputs --out eval_local
```

`scripts/eval_local.py` scores through the same `batch_evaluate` functions but keeps stricter bookkeeping around unavailable measurements: the OOPS! pitfall count needs a web service, so offline it is recorded as `null` and **excluded** from the structural score rather than read as "zero pitfalls found". Its results land in `eval_local/summary.csv` and `eval_local/aggregate.csv`, each aggregate stating the denominator its mean was taken over.

Both drivers are wired into `run_all_experiments.sh`:

```bash
# score the existing outputs/ tree without regenerating anything
RUN_LOCAL_EVAL=1 GENERATE=0 ./run_all_experiments.sh
```

#### Truncated generations are flagged, not hidden

`scripts/run_generation.py` detects a generation that ran out of output budget and records it three ways: `"truncated"` / `"truncation_signals"` in `metadata.json`, a `# ODPGEN-TRUNCATED` banner prepended to `ontology.ttl`, and — for runs recorded before the flag existed — the unterminated code fence still present in `raw_response.txt`. 160 of the 420 committed responses of the core dataset carry such a signal, all of them from the 1,024-token cap that the generation driver used to pin. The 33 GPT-5.4 outputs that `scripts/recover_outputs.py --recover-truncated` recovered from cut-off responses carry the banner `# ODPGEN-RECOVERED-FROM-TRUNCATED-RESPONSE` instead (see `outputs_gpt54_reruns_16k/README.md`).

The evaluation reads all three. Every per-artefact record carries `truncated` (`true` / `false` / `null` when no evidence survives) and a `truncation` block naming the evidence it used, and every aggregate reports:

- `n_truncated`, `n_complete`, `n_truncation_unknown` — which always sum to `n_files`;
- `mean_structural_score` / `mean_sev_score` over the **whole** group, with `structural_denominator` / `sev_denominator`;
- `mean_structural_score_complete` / `mean_sev_score_complete` over the artefacts known to be complete, with their own denominators.

Truncated artefacts are never removed from a denominator. To report on complete generations only, use the `_complete` columns, which state exactly how much of the corpus they cover. `truncated = null` means *unknown*, and is counted separately from *complete* on purpose.

#### Repairing an artefact and re-scoring only it

The reason `--local-root` exists is that a repaired output lives in the working
tree. The loop is:

```bash
python3 batch_evaluate.py --local-root outputs --out odp_eval              # score everything
python3 scripts/recover_outputs.py --apply                                 # repair what can be repaired
python3 batch_evaluate.py --local-root outputs --out odp_eval --rerun-failed
```

The third command re-scores only the artefacts whose existing record shows a
parse error. `summary.csv`, `aggregate.csv` and `run_manifest.json` still
describe the **whole** corpus: every record the pass did not touch is read back
from `odp_eval/` and carried, and each row says which it was in a
`record_origin` column (`this_run` / `carried_over`). `run_manifest.json` adds
`n_evaluated_this_run`, `n_carried_over` and `n_unreadable_records` beside
`n_files`, so a partial pass can never be mistaken for a full one — and can
never silently shrink the scored corpus. `--patch-oops` rebuilds the two CSVs
the same way, so they always agree with the JSON records beside them.

#### `--oops-url` with `--local-root`

The socket guard armed by `--local-root` refuses connections **the run was not
given**. An OOPS! endpoint passed explicitly with `--oops-url` is resolved
before the guard is armed and allowed through; `run_manifest.json` reports
`network_calls` (refused) and `network_allowed_calls` (permitted) separately,
alongside the `network_allowlist` it honoured. Without `--oops-url` the
allowlist is empty and `network_calls` should read `0`.

#### Legacy driver

```bash
python3 scripts/evaluate_outputs.py
```

The original driver, kept for the artefacts already in `results/`. It writes per-model/per-config JSON into `results/` plus the aggregate ranking in `results/summary.csv`, and does not carry the truncation verdict.

### 4. LLM-as-a-judge evaluation (optional)

`eval_judge/` provides a self-contained pipeline that scores generated ODPs along four semiotic dimensions (syntactic correctness, semantic accuracy, logical consistency, functional adequacy) using a judge LLM from a different provider than the generator. The article uses the single-candidate mode only (GPT-4o, temperature 0). The pipeline also has a pairwise mode, which runs each pair twice with the candidates swapped; its results in `eval_judge_results/gpt-4o/pairwise/` are not used in the article (see `eval_judge_results/README.md`).

```bash
# Run the whole pipeline
chmod +x eval_judge/run_all_experiments.sh
./eval_judge/run_all_experiments.sh

# Or run individual steps
python -m eval_judge.run_evaluation --mode single
python -m eval_judge.run_evaluation --mode pairwise \
    --model-a gpt-5.4 --model-b gemini-3.1-pro-preview
python -m eval_judge.aggregate_results

# Tables 6 and 7 of the article, from the single-mode results of both datasets
python3 scripts/judge_tables.py
```

Outputs land in `eval_judge_results/`.

### 5. User-based evaluation analysis

The questionnaires shown to experts, students and ODP authors were hosted on the companion ODP evaluation platform (<https://github.com/ebrahimnorouzi/odp-platform>). The platform exports one CSV file per evaluator pool; these exports are committed in `odp-platform-results/`, except those of the ODP authors:

| File | Pool |
| --- | --- |
| `expert-evaluation-responses.csv` | the 19 external experts (the primary pool of the article) |
| `us-responses.csv` | two co-authors who rated the generated ODPs of all items with the expert form (used only in the sensitivity analysis) |
| `students-responses.csv` | students |

The ODP authors' files (their own ODP plus one further item) are not released, because the ODP an author rated identifies them.

Evaluators are identified only by a pseudonymous platform token (`evaluator_token`, `session_id`); the files contain no names or e-mail addresses. Free-text answers are kept verbatim.

The article's user-based results (Tables 8–10 and 12) take the 19 external experts (`expert-evaluation-responses.csv`) as the primary pool; `us-responses.csv` enters only a sensitivity analysis. `python3 odp-platform-results/analyze_user_eval.py --external-only` reproduces them from this pool (the student rows of Table 10 from `students-responses.csv`) and writes its tables with the suffix `_external`.

`bash odp-platform-results/run.sh` runs the platform-side analysis: `analyze_user_eval.py` (Likert summaries, paired Wilcoxon signed-rank tests with rank-biserial effect sizes, Krippendorff's α, per-item means, adoption and time saved), `analyze_author_eval.py`, `analyze_students_eval.py` and `theme_analysis.py` (regex-based tagging of recurring issues in free-text fields). Without flags, as `run.sh` runs it, `analyze_user_eval.py` pools the external experts with the co-authors' ratings (and, where the files are present, the ODP authors' extra ratings), as an earlier version of the manuscript did, so these tables are not those of the article. Without the ODP authors' files, `analyze_author_eval.py` only prints a notice. The LaTeX tables are written to `odp-platform-results/latex/` (set `ODPGEN_LATEX_DIR` to write elsewhere).

---

## Companion repository: ODP evaluation platform

The online platform that collected the user evaluations is released separately at <https://github.com/ebrahimnorouzi/odp-platform>. It is a containerised FastAPI application that hosts per-evaluator questionnaire forms, randomly assigns patterns, and exports the responses as CSV. The evaluator-form question schemas used in this study (expert and student) are also archived in that repository.

---

## Data note

- `data/scenarios/pattern_scenarios.json` is the primary input: 14 scenarios derived from 10 peer-reviewed ODP papers (WOP 2023–2025 and the Cultural Heritage Survey ODP, SemDH 2026, CEUR-WS Vol-4212), each with its competency questions and reference ontology URL. It is the single source of truth for the CQs used in scoring.
- Generated outputs (`outputs/`) and automatic-evaluation results (`eval/`, `eval_results/`, `eval_local*/`, `results/`) are committed so reviewers can inspect the experimental artefacts without re-running every model.
- The pseudonymised user-evaluation exports of the external experts, the two co-authors and the students are committed in `odp-platform-results/` (see above); those of the ODP authors are not.
- `audit_report.json`, `recovery_report.json`, `truncated_cells.txt` and `remaining_cells.txt` record the audit of truncated generations and the recovery pass (`scripts/audit_artifacts.py`, `scripts/recover_outputs.py`).

---

## The WOP 2026 dataset (structural and LLM-as-a-judge evaluation)

The 14 papers of the [WOP 2026 workshop](https://odpa.github.io/workshop-on-ontology-design-and-patterns/2026/) (ISWC 2026, Bari) were screened with the same inclusion criteria as the original dataset: the paper proposes or discusses an ODP; the pattern is publicly available; and the paper reports both user stories (or an equivalent use-case narrative) and CQs. All 14 are listed in `data/odp.csv`.

Items that meet the criteria and have been extracted are in `data/scenarios/pattern_scenarios_wop2026.json`, in the same format as `pattern_scenarios.json`. Scenario text and CQs are verbatim from the paper or the CQ file it links to. Each reference ontology was downloaded and parsed with rdflib.

| Scenario | Paper | CQs | Reference ontology |
| --- | --- | --- | --- |
| `2026-w01-01` | LCAnet: A Modular Ontology Network for Life Cycle Assessment Knowledge Modeling | 10 | Core module `core/ontology.ttl`, which imports the five other modules |
| `2026-w04-01` | MAGE-Ontology: A Domain Ontology for Ghidra Malware Analysis | 10 | `symbol-ontology.owl` (Turtle), pinned commit |
| `2026-w05-01` | PEO: An Ontology to Scaffold Prompt Engineering for Foundation Models | 16 | `rbarile17/peo` `peo.owl` |
| `2026-w06-01` | Modeling User Requirements for Inclusive Pedestrian Routing with the PIIRRITE Ontology | 29 | `modelet_5/TBox.ttl` (modelets 1–5) |
| `2026-w07-01` | APLO: A Modular Adaptive Pedagogical Learning Orchestration Ontology for Neurosymbolic Educational Systems | 94 | `schema/full-schema.owl` (Turtle; all four modules) |
| `2026-w09-01` | Formalizing Data Structures Without Overdoing It (HACID data ontology) | 37 | `data.owl`, pinned to the commit matching the paper |
| `2026-w10-01` | An Ontology Design Pattern for Software Requirements | 5 | ODPA `SoftwareRequirements.ttl` |
| `2026-w11-01` | WISDOM: A Wearable Integrated Stress Data Ontology Model | 41 | `WISDOM.owl` |

In total there are 8 items and 242 CQs.

Notes on the extraction:

- **CQs from linked CQ files.** Where the paper prints only a subset and links the full list (PIIRRITE, APLO, WISDOM, HACID), the CQs come from that file. HACID's CQ file is pinned to the commit with the 37 CQs the paper describes.
- **MAGE-Ontology scenario (borderline).** The scenario comes from the repository's `documentation/use-case.md`, which is the paper's supplementary material. The paper itself gives only a one-sentence use case.
- **ArCo4Archives excluded.** Its 8 CQs were "elicited from the scenario", but the paper never states that scenario.

All 8 reference ontologies download and parse with `scripts/download_ground_truth.py`.

These items keep the leakage control of the study: they were published after the training cutoffs of all four open models. The article reports them as its second dataset, next to the core dataset (Tables 4, 6, 7 and 11), with the structural and LLM-as-a-judge evaluations only: the superfluous-element annotation and the user-based evaluation were not repeated. To generate them:

```bash
mkdir -p logs
GROUP=open nohup bash scripts/run_wop2026.sh > logs/wop2026_open.log 2>&1 &   # GPU: 4 open models
GROUP=api  nohup bash scripts/run_wop2026.sh > logs/wop2026_api.log  2>&1 &   # GPT-5.4, Gemini
```

`scripts/run_wop2026.sh` downloads the reference ontologies, checks for a CUDA-enabled PyTorch and `bitsandbytes` before it loads any open model, and writes to `outputs_wop2026/`. By default it uses the settings of the core dataset (1,024-token cap; both Llama models in 4-bit); the article's WOP 2026 experiment used `TOK=4096` (Table 3). APLO (94 CQs), WISDOM (41) and HACID (37) are larger than any item in the paper, so expect truncation at that cap. The committed `outputs_wop2026/` was generated with `TOK=4096` (the generator raises Gemini to 8192); 70 of the 240 outputs are still flagged as truncated (39 with a cap hit reported by the model, the rest by an unclosed code block or an incomplete final statement).

**Structural screening.** `batch_evaluate.py` reads CQs only from `data/scenarios/pattern_scenarios.json`, but the structural screening needs none, so run it with `--no-cq`:

```bash
python3 batch_evaluate.py --local-root outputs_wop2026 --no-cq --out eval_results_wop2026/odp_eval
python3 scripts/structural_table.py --in eval_results_wop2026/odp_eval --csv eval_wop2026/structural_by_model.csv
```

An output that parses to an empty graph counts as unparseable here (all 40 BLOOMZ outputs are empty files).

**OOPS! for the WOP 2026 outputs.** In November 2026 `oops.linkeddata.es` no longer answered, and the REST service of the current deployment at <https://oops.inf.uva.es/> returned `wrong_execution` for every request, while its web form scanned normally. `batch_evaluate.py` therefore also accepts the form as an endpoint: an `--oops-url` ending in `response.jsp` sends the same RDF/XML through the form (keeping no copy of the ontology) and reduces the HTML result to the fields of a REST scan. On 13 main-study outputs scanned both ways, 12 gave the same important and critical pitfalls. The committed WOP 2026 records were scanned this way:

```bash
python3 batch_evaluate.py --local-root outputs_wop2026 --out eval_results_wop2026/odp_eval --no-cq --patch-oops --oops-url https://oops.inf.uva.es/response.jsp --workers 2
python3 scripts/structural_table.py --in eval_results_wop2026/odp_eval --csv eval_wop2026/structural_by_model.csv
```

Python's `requests` validates the server's certificate (HARICA root); older `curl` CA bundles do not include that root.

The LLM judge takes the scenario file as an argument, so it runs on the extension directly:

```bash
nohup bash scripts/run_wop2026_judge.sh > logs/wop2026_judge.log 2>&1 &
```

It uses the paper's judge settings: GPT-4o at temperature 0, single-candidate mode, GPT-5.4 skipped as same-family, BLOOMZ excluded. It needs `OPENAI_API_KEY` in `.env` and `pip install -r requirements_judge.txt`. Results go to `eval_judge_results_wop2026/gpt-4o/`, with the report in `aggregated/judge_report.md`. Each judged ODP is cached together with the SHA-256 of its `ontology.ttl`, so the script can be started while generation is still running. Re-running it judges only new outputs or outputs whose file changed. The judge reads `ontology.ttl` without the `# ODPGEN-TRUNCATED` banner that the generator prepends to truncated outputs: the banner tells the reader not to score the file, and the judge followed it. The core-dataset outputs that the judge read carry no banner.

---

## Tests

```bash
pip install pytest
pytest tests/
```

In release v1.0-tgdk, 18 of the 603 tests fail, all in `tests/test_odp_structural.py`. They test `scripts/odp_structural.py`, an offline connectivity measure that no other script imports, and have failed since the module was added (commit `6de302d`):

- in six, the measure breaks one of its own invariants on reference ODPs or generated outputs (I4, I7, I8, I10, I12a, and the mutation check of the real measure, which fails on I10);
- I13, a text scan of the module for silent zero defaults, flags a docstring and three tuple literals;
- eleven stop on a `TypeError` in the test code (I5 and the ten mutant checks of N2).

The measure computes none of the article's scores. The article uses its output, `eval_connectivity/connectivity_per_output.csv`, for one remark only: no parsed Llama-2-70B output of the core dataset declares a domain and a range for a property. A plain RDF parse confirms it, since those 46 outputs contain no `rdfs:domain` or `rdfs:range` triple. The 70 GPT-5.4 rows of that CSV were computed on the GPT-5.4 files before the recovery pass and do not match `outputs/gpt-5.4/`.

The two deep-taxonomy tests in `tests/test_odp_structural_robustness.py` must finish within 60 seconds and can time out on a busy machine.

---

## Licence

The source code is released under the MIT licence (`LICENSE`). The data produced in this study (generated ODPs, evaluation results, annotations and the pseudonymised questionnaire exports) are released under CC BY 4.0. Third-party material keeps its original licence: the reference ODPs in `data/ground_truth/` and `data/ontologies_retrived/`, and the scenarios and competency questions quoted from the source papers listed in `data/odp.csv`.

---

## Citation

Citation metadata for this repository is in `CITATION.cff` (GitHub shows a "Cite this repository" button). Please also cite the accompanying article:

> A. S. Lippolis, E. Norouzi, A. G. Nuzzolese, H. Sack, A. Gangemi. *Generating Ontology Design Patterns with LLMs: An Empirical Evaluation on Recently Published Patterns.* Submitted to Transactions on Graph Data and Knowledge (TGDK), 2026.
