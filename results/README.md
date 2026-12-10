# Results

All outputs of the project. **Final results** are listed first; everything under "Development history" was used while building the system and is kept for reference.

## Final results

### Finding the clauses (LLM extraction)

| File | What it is |
| --- | --- |
| `final_test_summary.csv` | **Headline results** on the 100 held-out test contracts: our pipeline vs TF-IDF |
| `final_test_by_clause.csv` | The same, per clause type |
| `final_test_pipeline.jsonl` | Every answer from our pipeline on the test contracts (found or absent, quotes) |
| `final_test_full.jsonl` | Whole-contract LLM baseline on the test contracts |
| `final_test_tfidf.jsonl` | TF-IDF baseline on the test contracts |
| `final_unseen_dev_summary.csv` | Supplementary results on 310 unseen dev contracts: pipeline vs TF-IDF |
| `final_unseen_dev_by_clause.csv` | The same, per clause type |
| `final_unseen_dev_pipeline.jsonl` | Every answer from our pipeline on the 310 contracts |
| `final_unseen_dev_tfidf.jsonl` | TF-IDF baseline on the 310 contracts |

### Rating the risk (LLM rating + rubric)

| File | What it is |
| --- | --- |
| `risk_all_contracts.csv` | One row per contract (all 510): overall risk score and level for each party, top risky clauses |
| `risk_all_clauses.csv` | One row per clause found, per party: score, level, reason and the AI's answers |
| `rate_test.jsonl`, `rate_unseen_dev.jsonl`, `rate_dev0_49.jsonl`, `rate_dev50_99.jsonl` | Full LLM rating output (answers + two-sided report) for each group of contracts |
| `rate_test_summary.csv` | Share of Low / Medium / High per clause type |
| `contract_risk_test.csv`, `contract_risk_unseen_dev.csv` | Per-contract risk summaries for those groups |
| `risk_hand_labels.csv` | Blind labelling sheet: team labels vs LLM rating levels |
| `risk_hand_labels_agreement.txt` | Agreement between the team's labels and the LLM rating |

## Development history

| File | What it is |
| --- | --- |
| `retrieval_dev.csv` | Search step: how often the right passage is in the top results, per clause type |
| `extract_dev1.jsonl`, `extract_dev20*`, `extract_dev50*` | Extraction prompt versions (v1 to v6) checked on dev contracts 0–49 |
| `extract_tune_v5.jsonl`, `extract_tune_v6.jsonl` | Prompt tuning runs on dev contracts 50–99 |
| `baseline_tfidf_dev50*` | TF-IDF baseline during development |
| `final_test_*_n3*` | 3-contract smoke test before the full test run |

Which contracts are in each group: [`notes/data_split.md`](../notes/data_split.md).
