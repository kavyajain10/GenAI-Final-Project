# CUAD label noise seen in dev extraction errors (for the write-up)

From `show_errors.py` on 50 dev contracts (Dec 1, prompt v2). These "errors" look like
cases where the model is right, or arguably right, and CUAD's labels are missing or inconsistent.

| Clause type | Contract | What happened | Why it looks like label noise |
|---|---|---|---|
| Ip Ownership Assignment | ADAPTIMMUNETHERAPEUTICSPLC_04_06_2017 (Strategic Alliance) | Model flagged "All results, data and work product ... generated in the conduct of the Studies shall be owned by Adaptimmune Limited." CUAD: absent. | Work product created by MD Anderson becoming Adaptimmune's property fits CUAD's own definition. |
| Exclusivity | AlliedEsportsEntertainmentInc_20190815 | Model flagged "WPT ... shall not authorize a Zynga Competitor to commercially exploit the Licensed Property ... via a license similar to the license granted herein." CUAD: absent. | A promise not to license the same rights to a competitor is exclusive dealing. |
| Termination For Convenience | BLUEROCKRESIDENTIALGROWTHREIT_06_01_2016 (Agency) | CUAD labels termination "if the Company shall have failed, refused or been unable ... to perform". Model said not found. | That is termination for cause, not for convenience. |
| Post-Termination Services | ABILITYINC_06_15_2020; ADAMSGOLFINC_03_21_2005 | Model flagged return of work product / ceasing use of a name after termination. CUAD: absent. | These are post-termination obligations under CUAD's broad wording. CUAD labels them inconsistently across contracts. |
| Non-Compete vs Exclusivity | AMERICANPHYSICIANSCAPITALINC_03_31_2003; ANIXABIOSCIENCESINC_06_09_2020 | The same passage is labeled Non-Compete in one contract and appears as the Exclusivity answer in another. | CUAD often puts one sentence under both types, so "wrong type" errors are partly a matter of definition. |

Not label noise but a pipeline issue (now fixed): real quotes were rejected as "made up" when the
contract has a page footer inside the clause (e.g. `40 Source: AIMMUNE THERAPEUTICS, INC., 8-K, 2/5/2020`)
or the model dropped one word. `quote_check.py` now allows a few extra contract words between quote words.
Every quote word must still appear in order. Tested: 0 of 172 altered quotes (one word replaced) were accepted.

Suggested write-up line: "On a manual review of N false positives, about X% were defensible readings
that CUAD did not label, so the reported precision is a lower bound." Fill in X after reviewing more examples.
