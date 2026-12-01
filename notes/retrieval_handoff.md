# Retrieval handoff to extraction

Dec 1, 2026 · from the retrieval stream

Retrieval is done: all 15 clause types reach r@5 ≥ 0.85 on the 410 dev contracts (average 0.94). Most remaining extraction errors come from the LLM step, not from retrieval.

## Retrieval status

Three types were below target this morning; all three now pass. The other 12 types did not change (0.88–0.98). Full table: `results/retrieval_dev.csv`.

| Clause type | r@5 before | r@5 now | Chunks sent |
| --- | --- | --- | --- |
| Ip Ownership Assignment | 0.83 | 0.86 | 10 |
| Minimum Commitment | 0.78 | 0.86 | 10 |
| Exclusivity | 0.77 | 0.88 | 5 (was 10) |

Exclusivity and Minimum Commitment were tuned on every other dev contract and checked on the rest: 0.86 and 0.87 on the held-out half.

## What changed in src/retrieval.py

Two commits on `main` (a7ffad2, fd1aa69). Please `git pull` before your next run.

- **IP Ownership Assignment:** keyword matches ownership wording only ("hereby assigns", "right, title and interest", "work made for hire"), not every mention of "intellectual property".
- **Exclusivity:** keyword skips "non-exclusive", "exclusive remedy" and "sole discretion". New query for exclusive licence grants (about 35% of CUAD answers). Now 5 chunks instead of 10.
- **Minimum Commitment:** keyword skips "a minimum of 30 days notice". 4 new queries for wordings without "minimum". Keyword boost 0.30 for this type only (new `BOOST_BY_TYPE`; all others stay 0.15).

## Effect on extraction

I re-ran your v3 prompt on the same 50 dev contracts and model (gemini-3.5-flash-lite); only retrieval changed. Recall went up 3 points; precision did not move.

| | Precision | Recall | Absent acc. | Made-up |
| --- | --- | --- | --- | --- |
| v3, old retrieval | 0.77 | 0.80 | 0.91 | 1% |
| v3, new retrieval | 0.77 | 0.83 | 0.89 | 0% |
| Minimum Commitment only | 0.71 → 0.76 | 0.48 → 0.62 | | |

Results: `results/extract_dev50_v3_newret.jsonl` and `results/extract_dev50_v3_newret_scores.txt`. Your v3 files used the old retrieval, so compare new prompts against these instead.

**Watch the noise:** Post-Termination Services recall moved from 0.39 to 0.56 although its retrieval did not change. All 15 types share one prompt, so changing any chunk shifts every answer. At 50 contracts, a change of 1–3 contracts per type is within noise.

## What this means for extraction

Retrieval decides what the LLM sees, so it sets the ceiling on recall. Precision depends on how the LLM reads what it sees. Example: Minimum Commitment's right chunk is now in the prompt 92% of the time, but the LLM finds it 62% of the time.

In the 50-contract v2 results, retrieval caused 1 of 47 errors for these three types:

- **Non-Compete (recall):** 8 of 9 misses had the right chunk in the prompt; the model said "not there". The missed clauses are narrow ones: no ads for competitors, no association with a competitor's product, no developing a competing compound.
- **Post-Termination Services (precision):** 19 false alarms. In 337 gold PTS answers from the other 360 dev contracts, survival lists are 1% and "stop using the name/marks" is 0%, yet the model flags both.
- **IP Ownership (precision):** some false alarms are clear model errors (records "are the property of", a WHEREAS recital, a licence grant, each party keeping its own improvements); a few are arguable labels.

Suggested next steps:

1. Allow several quotes per type (`quotes: list[str]`). CUAD marks 2.6 PTS passages per contract on average, so one quote often picks a valid passage that is not the marked one.
2. Non-Compete: add the narrow restrictions above to "Counts", and drop "if unsure, found=false" for this type.
3. PTS: add survival lists, ceasing use of names/marks, and indemnity/confidentiality simply continuing to "Does not count".
4. IP: add records/data being someone's property, recitals, licences, and each party keeping its own IP to "Does not count".
5. Tune prompts on a different set of dev contracts from the 50 you report, and compare versions on 100+ contracts. Each run of 50 costs about 50 requests.
