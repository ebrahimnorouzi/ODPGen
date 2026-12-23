# eval_judge_results/ — LLM-as-a-judge evaluation, core dataset

Table numbers refer to the TGDK article (release `v1.0-tgdk`). The WOP 2026 dataset has the same layout in `../eval_judge_results_wop2026/`.

## Used in the paper

| Path | Content |
|---|---|
| `gpt-4o/single/<model>/<config>/<item>.json` and `.raw.txt` | One record per judged output: the scores of GPT-4o (1–10) and its raw reply. GPT-5.4 is not judged, because it comes from the same provider as the judge. |
| `gpt-4o/single_summary.csv` | The 325 records in one table (65 judged outputs for each of the five other LLMs). Source of Tables 6 and 7, which `python3 scripts/judge_tables.py` prints. |
| `gpt-4o/aggregated/` | `by_model.csv`, `by_config.csv`, `by_scenario.csv` and `judge_report.md`, written by `python -m eval_judge.aggregate_results`. They include BLOOMZ-7B1 and round binary floats, so they differ from Tables 6 and 7 in places. |

## Not used in the paper

| Path | What it is |
|---|---|
| `single/`, `single_summary.csv` | Copies of `gpt-4o/single/` and `gpt-4o/single_summary.csv` from an earlier layout. The 650 files have the same content and differ only in their line endings. |
| `gpt-4o/pairwise/`, `gpt-4o/pairwise_gpt-5.4_vs_gemini-3.1-pro-preview.csv` | A pairwise comparison of GPT-5.4 and Gemini 3.1 Pro, run on 4 April 2026 with GPT-4o as judge. The paper reports no pairwise evaluation: GPT-5.4 and the judge come from the same provider. |
| `eval.pdf` | A nine-page report on the judge pipeline, dated 24 April 2026, written before the article. The article's Section 3.4 and Section 5 replace it. |
