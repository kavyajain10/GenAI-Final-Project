# Which contracts were used for what

CUAD v1 has 510 contracts. `data/split.json` (seed 42) puts 410 in **dev** and 100 in **test**.
"Dev contract N" means position N in `sorted(split["dev"])` (alphabetical by title, counting from 0).

| Contracts | How many | Used for | Can we report extraction scores on it? |
| --- | --- | --- | --- |
| Test | 100 | Nothing until the final run (`src/final_eval.py --set test`) | **Yes: headline numbers.** Never seen by any part of the project. |
| Dev 0–49 | 50 | Checking each prompt version once after tuning (`extract.py --n 50`) | Reported as dev scores while developing. Prompt versions were chosen partly on these, so they are not clean. |
| Dev 50–99 | 50 | Prompt tuning: errors read and the prompt changed (v5, v6) (`extract.py --start 50 --n 50`) | No. The prompt was fitted to them. |
| Dev 100–409 | 310 | No LLM prompt was run or tuned on them. Used for: retrieval queries checked on all 410 dev; TF-IDF training; the v5 clause notes for 5 weak types (Exclusivity, Minimum Commitment, Liquidated Damages, Non-Compete, Post-Termination Services) were written after reading CUAD's answers in these contracts | **Yes: supplementary numbers** (`src/final_eval.py --set unseen_dev`). Slightly optimistic for those 5 types and for retrieval. |

## What each system was trained or tuned on

| System | Trained / tuned on | Scored on test | Scored on dev 100–409 |
| --- | --- | --- | --- |
| Pipeline (retrieval + LLM + quote check) | Retrieval: all 410 dev. Prompt: dev 50–99 (tuning), dev 0–49 (checks), notes from dev 100–409 answers | Yes | Yes, with the caveats above |
| Whole-contract LLM | Same prompt as the pipeline, no retrieval | Yes | Optional (310 long requests) |
| TF-IDF + logistic regression | Test run: all 410 dev contracts. Dev 100–409 run: out-of-fold, 5 folds, each fold scored by a model trained on dev 0–99 + the other 4 folds | Yes | Yes (out-of-fold) |

## What to put in the write-up

* Headline table: the 100 test contracts, all three systems.
* Supplementary table: dev 100–409 (310 contracts), pipeline and TF-IDF, labelled "never used for prompt tuning; clause notes for 5 types drawn from their labels".
* Do not report dev 50–99 as results. Dev 0–49 numbers only show progress between prompt versions.
