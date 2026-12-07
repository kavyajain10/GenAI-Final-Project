# Risk Rubric

How each clause type is scored. Rules: `src/risk_rubric.json`. Maths: `src/risk_score.py`. Answers picked by AI #2: `src/rate.py`.

## How a clause is scored

1. AI #2 answers 2 to 4 multiple-choice questions about the quoted clause.
2. Each answer has a score from 0 (safe) to 3 (risky).
3. Clause score = sum of (weight x answer score). Weights add up to 1, so the score is 0 to 3.
4. Level: **Low below 1.3, Medium 1.3 to below 2.0, High 2.0 and above.**

| Rule | Detail |
|---|---|
| Both sides | The AI answers with `party_a` / `party_b` (first and second party named). Every clause is scored twice, once from each party's side. |
| Unclear | If the clause does not say, the answer is `unclear` = 1.5. |
| Overrides | Checked first. A clause that only restricts the other party is Low. |
| Contract type | A few answer scores change by contract type (listed per clause). |
| Linked pairs | Notice Period is Low unless the contract renews automatically. Cap and Uncapped Liability are shown together. |
| Missing clause | No score; shows a warning, good news or info message. |
| Whole contract | Average of the three highest clause scores, same bands. |

Example: Notice Period, 120 days, either party can stop, no window = 0.60 x 3 + 0.25 x 0 + 0.15 x 0 = **1.80, Medium**.

How the numbers were set: parameters and values come from the wording in CUAD's 410 dev contracts; weights and scores follow legal guides (sources at the end), with 0 = market standard; bands come from AI #2's real scores on the 310 unseen dev contracts (3,772 clause scores, both sides): Low/Medium at about the 33rd percentile and Medium/High at about the 70th percentile of scores that are not overrides. On those contracts this gives Low 48%, Medium 29%, High 23% overall.

## 1. Cap On Liability

Limits how much a party can be made to pay if things go wrong. In 227 of 410 dev contracts. Common wording: Mutual wording 31%; damage-type exclusion only 40%; lost profits named 19%; fee-based cap 12%; fixed dollar cap 4%; claim deadline 2%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Whose liability is limited (who is protected)? (`protected_party`) | 0.30 | `you` 0; `both` 1.5; `other` 3 | A one-sided cap is the main red flag [1][3] |
| How is the limit set? (`cap_form`) | 0.40 | `excludes_indirect_only` 1; `total_fees_or_12_months_or_more` 1; `fixed_dollar_amount` 1.5; `less_than_12_months_fees` 2; `refund_or_sole_remedy` 3 | Market default is 12 months of fees; below that favours the protected side [1][2][4] |
| Which damage types are excluded? (`indirect_damages_excluded`) | 0.15 | `none` 0; `indirect_consequential` 1; `includes_lost_profits` 2 | Lost profits are often the largest real loss [4] |
| Is there a deadline to bring a claim? (`claim_time_limit`) | 0.15 | `none` 0; `one_year_or_more` 1; `less_than_one_year` 3 | A short window can bar a valid claim before the cap matters [5] |

- Override: protected_party = you gives Low.
- If missing (warn): No limit on liability found: there is no ceiling on what either side can claim.

## 2. Uncapped Liability

Exceptions to the cap: liability that has no limit. In 91 of 410 dev contracts. Common wording: Indemnity carve-out 49%; confidentiality 23%; wilful misconduct 20%; gross negligence 17%; fraud 10%; IP 10%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Whose liability is unlimited? (`uncapped_party`) | 0.55 | `you` 3; `both` 1.5; `other` 0 | Unlimited exposure for you is the risk; for them it is protection |
| What is left uncapped? (`carve_out_scope`) | 0.45 | `fraud_wilful_gross_negligence_only` 1; `adds_confidentiality_or_ip` 2; `indemnities_or_broad` 3 | Fraud and gross negligence are standard and often uncappable by law; indemnities are the big exposure [6][7] |

- Override: uncapped_party = other gives Low.

## 3. Liquidated Damages

A fixed amount or fee that must be paid on a breach or early exit. In 50 of 410 dev contracts. Common wording: "Liquidated damages" named 50%; termination fee 19%; percent of fees 15%; fixed sum 13%; "not a penalty" wording 12%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who must pay? (`payer`) | 0.40 | `you` 3; `both` 2; `other` 0 | Who pays decides who is at risk |
| How big is the amount? (`amount`) | 0.35 | `service_credits_or_small` 1; `fixed_sum_or_percent` 2; `remaining_fees_or_multiple` 3 | Courts test whether the amount is proportionate; large sums are the danger [8][9] |
| What triggers it? (`trigger`) | 0.25 | `missed_deadline_or_service_level` 1; `early_termination` 2; `any_breach_or_restriction` 3 | Broad triggers make the payment easy to set off |

- Override: payer = other gives Low.

## 4. Renewal Term

What happens when the first term ends: does the contract renew, and how? In 145 of 410 dev contracts. Common wording: Automatic renewal 67%; option or mutual agreement 15%; one-year renewals 34%; successive (unlimited) 51%; price change on renewal 8%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| How does it renew? (`renewal_type`) | 0.45 | `automatic` 3; `other_option` 2; `you_option` 0; `mutual_agreement` 0 | Automatic renewal is the trap; an option you hold is safe [10][11] |
| How long is each renewal? (`renewal_length`) | 0.30 | `one_month_or_less` 0; `up_to_one_year` 1; `one_to_three_years` 2; `more_than_three_years` 3 | Longer renewals lock you in longer; NY law exempts renewals of one month or less [10] |
| How many times can it renew? (`renewal_limit`) | 0.15 | `limited` 0; `unlimited` 2 | Unlimited renewals never end on their own |
| Can the other side change price/terms on renewal? (`terms_on_renewal`) | 0.10 | `same_terms` 0; `you_sets_new_terms` 0; `other_sets_new_terms` 3 | Renewing at the other side's 'then-current rates' allows price rises |

- Override: renewal_type = you_option gives Low.
- Override: renewal_type = mutual_agreement gives Low.
- Override: renewal_length = one_month_or_less gives Low.
- Supply/distribution contracts: renewal_length `one_to_three_years` 1.5.
- Licensing contracts: renewal_length `one_to_three_years` 1.5.

## 5. Notice Period To Terminate Renewal

How far in advance you must say 'do not renew'. In 89 of 410 dev contracts. Common wording: 30 days 21%; 60 days 18%; 90 days 13%; 120+ days or months 27%; either party can stop 58%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| How much notice is needed to stop renewal? (`notice_length`) | 0.60 | `30_days_or_less` 0; `31_to_60_days` 1.25; `61_to_90_days` 2.5; `more_than_90_days` 3 | Most SaaS deals use 30 days; long windows are easy to miss [12][13] |
| Who is allowed to stop the renewal? (`who_can_stop`) | 0.25 | `both` 0; `you` 0; `other` 3 | If only the other side can stop it, you cannot leave |
| Must notice be given inside a short window? (`narrow_window`) | 0.15 | `no` 0; `yes` 3 | A short window is the easiest deadline to miss [13] |

- If missing (warn if auto renews): The contract auto-renews but no notice period was found: check how to stop it.

## 6. Termination For Convenience

A party can end the contract without any reason, just by giving notice. In 144 of 410 dev contracts. Common wording: 'Any reason / without cause' 62%; either party 26%; notice of 30 days or less 24%; 60-90 days 21%; 180+ days 10%; fee mentioned 13%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who can end the contract without a reason? (`who_can_terminate`) | 0.50 | `you` 0; `both` 1; `other` 3 | A one-sided right lets the other side walk away at will [14][15] |
| How much warning do you get before it ends? (`notice_to_you`) | 0.30 | `none_or_immediate` 3; `up_to_30_days` 2; `31_to_90_days` 1; `more_than_90_days` 0 | Notice is the main protection for the side being dropped [14] |
| Is money paid when someone exits early? (`exit_payment`) | 0.20 | `you_get_paid` 0; `no_payment` 1.5; `you_pay_to_exit` 3 | Fees or wind-down payments decide who bears the cost of exit [16] |

- Override: who_can_terminate = you gives Low.
- Supply/distribution contracts: notice_to_you `31_to_90_days` 2, `up_to_30_days` 3.
- If missing (warn): Nobody can leave without a reason: you are locked in until the term ends.

## 7. Post-Termination Services

Duties that continue after the contract ends. In 149 of 410 dev contracts. Common wording: Payments continue 19%; transition or assistance 16%; licence continues 15%; sell-off of inventory 15%; records or audit 9%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who must keep doing things after the end? (`obligated_party`) | 0.25 | `you` 3; `both` 2; `other` 0 | Duties after the end cost the side that owes them |
| What must they do? (`obligation_type`) | 0.35 | `keep_records_or_allow_audit` 1; `other` 1.5; `keep_paying` 1.5; `transition_or_keep_supplying` 3 | Transition help and continued supply are the heaviest duties [17] |
| For how long? (`duration`) | 0.25 | `up_to_6_months` 1; `6_to_12_months` 2; `more_than_one_year` 3 | Sell-off and transition periods are usually 30-180 days [18] |
| Is this extra work paid? (`paid`) | 0.15 | `paid` 0; `unpaid` 3 | Unpaid post-termination work is a direct cost [17] |

- Override: obligated_party = other gives Low.

## 8. Non-Compete

Stops a party from competing in a business, product area or region. In 101 of 410 dev contracts. Common wording: 'Competing / similar products' 67%; during the term only 26%; after the end 13%; territory named 17%; worldwide 3%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who is restricted? (`restricted_party`) | 0.30 | `you` 3; `both` 2; `other` 0 | Only a restriction on you limits your business |
| How long does it last? (`duration`) | 0.25 | `during_term_only` 1; `up_to_one_year_after` 2; `more_than_one_year_after` 3 | Courts weigh duration with geography; longer needs narrower [19][20] |
| Where does it apply? (`geography`) | 0.20 | `specific_territory` 1; `country` 2; `worldwide_or_unstated` 3 | Worldwide or unstated scope is the broadest restraint [20][21] |
| What activity is restricted? (`activity_scope`) | 0.25 | `specific_product_or_customer` 1; `competing_products_in_field` 2; `entire_business` 3 | A ban on your whole line of business hurts most [19] |

- Override: restricted_party = other gives Low.
- Supply/distribution contracts: duration `up_to_one_year_after` 1.5.
- Services contracts: duration `during_term_only` 1.5, `up_to_one_year_after` 2.5.
- If missing (good): No non-compete found: you are free to work with competitors.

## 9. Exclusivity

A party may deal only with the other party (or may not deal with anyone else). In 145 of 410 dev contracts. Common wording: Exclusive appointment or licence 39%; territory named 28%; tied to minimum targets 9%; worldwide 6%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who is tied to deal only with the other? (`bound_party`) | 0.35 | `you` 3; `both` 2; `other` 0 | Being the one tied down is the risk; the other being exclusive to you is a benefit |
| How broad is it? (`scope`) | 0.25 | `narrow` 1; `broad_field_or_country` 2; `worldwide_all_products` 3 | Scope, territory and products decide how much is locked up [22] |
| How long? (`duration`) | 0.20 | `short` 1; `full_term` 2; `beyond_term` 3 | Harm grows with the length of the exclusive term [23] |
| Can the bound party get out of it? (`way_out`) | 0.20 | `yes` 0; `no` 3 | An exit or performance trigger limits the downside [24] |

- Override: bound_party = other gives Low.
- Licensing contracts: duration `full_term` 1.5.
- If missing (good): No exclusivity found: you can work with others.

## 10. Minimum Commitment

A party must buy, sell or pay at least a minimum amount. In 129 of 410 dev contracts. Common wording: Termination if missed 11%; minimum payment or royalty 11%; sales targets 9%; minimum purchase 8%; lose exclusivity 7%; rising minimums 6%; shortfall payment 4%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who must meet the minimum? (`obligated_party`) | 0.30 | `you` 3; `both` 2; `other` 0 | The side that must buy or sell carries demand risk [25] |
| What happens if the minimum is missed? (`shortfall_consequence`) | 0.40 | `none_stated` 1; `lose_exclusivity_or_discount` 2; `termination` 2; `pay_the_shortfall` 3 | Take-or-pay (paying the gap) shifts all demand risk to the buyer [25][26] |
| Does the minimum go up over time? (`increases`) | 0.15 | `flat` 0; `increases` 3 | Rising minimums get harder every year |
| Over what period is it measured? (`period`) | 0.15 | `per_order_or_short` 1; `annual` 2; `multi_year_fixed` 3 | Fixed multi-year totals remove flexibility [26] |

- Override: obligated_party = other gives Low.
- If missing (good): No minimum commitment found: you are not forced to buy or sell a set amount.

## 11. Ip Ownership Assignment

Intellectual property created or held by one party becomes owned by the other. In 103 of 410 dev contracts. Common wording: 'Hereby / shall assign' 26%; deliverables or work product 18%; improvements 17%; licence back 11%; work made for hire 7%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who ends up owning the IP? (`receiving_party`) | 0.40 | `other` 3; `both` 1.5; `you` 0 | Giving away your IP is the loss; receiving theirs is a gain |
| What IP is transferred? (`ip_scope`) | 0.40 | `specific_deliverables` 1; `improvements_to_their_products` 1; `all_ip_created` 2; `includes_background_ip` 3 | Over-assignment, especially of pre-existing (background) IP, is the classic risk [27][28] |
| Can the original owner still use it? (`license_back`) | 0.20 | `yes` 0; `no` 3 | Without a licence back you may not reuse your own work [28] |

- Override: receiving_party = you gives Low.
- Services contracts: ip_scope `specific_deliverables` 0.5.
- Collaboration contracts: ip_scope `all_ip_created` 2.5.

## 12. Change Of Control

Rights triggered if a party is bought, merges or changes owner. In 102 of 410 dev contracts. Common wording: Termination right 42%; notice 36%; consent 23%; merger named 23%; only if buyer is a competitor 8%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Whose sale or merger triggers it? (`applies_to`) | 0.40 | `you` 3; `both` 2; `other` 0 | Only your own sale can cost you the contract |
| What happens then? (`consequence`) | 0.45 | `notice_only` 0.5; `consent_required` 2; `other_may_terminate` 3; `automatic_termination` 3 | Termination or consent can block or devalue a sale of your business [29][30] |
| Does any buyer trigger it? (`acquirer`) | 0.15 | `competitor_only` 0; `any` 3 | A competitor-only trigger is much narrower [30] |

- Override: applies_to = other gives Low.
- Override: consequence = notice_only gives Low.

## 13. Anti-Assignment

A party cannot transfer the contract to someone else without consent. In 302 of 410 dev contracts. Common wording: Consent required 65%; mutual wording 33%; 'void' 18%; affiliate exception 18%; 'not unreasonably withheld' 15%; merger exception 13%; sole discretion 2%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who is restricted? (`restricted_party`) | 0.35 | `you` 3; `both` 1.5; `other` 0 | Only a restriction on you limits your options |
| What permission is needed? (`consent_standard`) | 0.35 | `notice_only` 0; `not_unreasonably_withheld` 1; `consent_no_standard` 2; `sole_discretion_or_prohibited` 3 | Sole discretion is a veto; 'not unreasonably withheld' is the middle ground [31][32] |
| Any transfers allowed without consent? (`exceptions`) | 0.20 | `affiliates_and_merger` 0; `affiliates_only` 1.5; `none` 3 | No affiliate or merger exception lets the other side hold up a sale [32] |
| Is a transfer without consent void? (`void_if_breached`) | 0.10 | `no` 0; `yes` 2 | 'Void' makes a mistaken transfer worthless, not just a breach [32] |

- Override: restricted_party = other gives Low.
- If missing (good): No assignment restriction found: the contract can be transferred.

## 14. Governing Law

Which place's law applies, and where disputes are heard. In 352 of 410 dev contracts. Common wording: New York 22%; California 14%; Delaware 9%; other US states 26%; foreign 13%; forum also named 17%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Whose law applies? (`law`) | 0.60 | `you_home` 0; `neutral_us_state` 1; `foreign_to_both` 2; `other_home` 2.5 | Unfamiliar law means extra legal cost [33][34] |
| Where must disputes be heard? (`forum`) | 0.40 | `you_home` 0; `not_stated` 1; `neutral` 1; `arbitration` 1.5; `other_home` 3 | An exclusive forum in the other side's home is a real cost to sue or defend [33][35] |

- If missing (info): No governing law stated: a court would decide which law applies.

## 15. Insurance

A party must carry insurance for the other party's benefit. In 136 of 410 dev contracts. Common wording: General liability 18%; additional insured 15%; certificates 15%; product liability 12%; $1M 11%; $2-5M 12%; $10M+ 3%.

| Question (parameter) | Weight | Answers and scores | Why |
|---|---|---|---|
| Who must carry insurance? (`insured_party`) | 0.30 | `you` 3; `both` 1.5; `other` 0 | Insurance is a cost for the side that must carry it |
| What is the highest required limit? (`highest_limit`) | 0.35 | `not_stated` 1; `up_to_2m` 1; `2m_to_5m` 2; `over_5m` 3 | $1M per occurrence / $2M aggregate is the common baseline [36][37] |
| What kind of cover? (`coverage_types`) | 0.20 | `general_liability_only` 1; `several_standard` 2; `specialist` 3 | Specialist cover costs more than general liability [37] |
| Must they add the other party to the policy? (`extra_terms`) | 0.15 | `no` 0; `yes` 1 | Additional insured and waivers are common add-ons [36] |

- Override: insured_party = other gives Low.

## Sources

1. [UpCounsel, Limitation of Damages Clause](https://upcounsel.com/limitation-of-damages-clause)
2. [Bind Legal, Limitation of liability: what is standard (2026)](https://bindlegal.com/resources/guides/limitation-of-liability-clause/)
3. [ContractSafe, Limitation of liability](https://www.contractsafe.com/glossary/limitation-of-liability)
4. [Aline / gc.ai clause libraries (12-month cap study, lost-profits red flags)](https://gc.ai/clauses/limitation-of-liability)
5. [Vaquill, Limitation of liability: caps, carve-outs](https://www.vaquill.ai/clauses/limitation-of-liability)
6. [National Law Review, Limitations of liability: exceptions and caps](https://natlawreview.com/article/contract-corner-limitations-liability-exceptions-and-caps)
7. [ACC, Top ten considerations: contract provisions to manage business risks](https://acc.com/resource-library/top-ten-considerations-contract-provisions-manage-business-risks-united-states)
8. [Nolo, When are liquidated damages enforceable](https://www.nolo.com/legal-encyclopedia/when-are-liquidated-damage-provisions-enforceable.html)
9. [ABA, Delaware court on liquidated damages](https://www.americanbar.org/groups/litigation/resources/newsletters/commercial-business/delaware-court-casts-doubt-enforceability-liquidated-damages-provision/)
10. [N.Y. General Obligations Law 5-903 (auto-renewal notice)](https://codes.findlaw.com/ny/general-obligations-law/gob-sect-5-903/)
11. [Westfair, NY appellate court on automatic renewal](https://westfaironline.com/?p=64196)
12. [Common Paper, Auto-renewal clauses (84% use 30 days)](https://commonpaper.com/clause/auto-renewal/)
13. [SpotDraft, Automatic renewal clauses guide](https://www.spotdraft.com/blog/automatic-renewal-clauses-guide)
14. [Morgan Lewis, Termination for convenience (2026)](https://www.morganlewis.com/blogs/sourcingatmorganlewis/2026/07/termination-for-convenience-the-battle-over-free-will)
15. [LegalVision, Termination for convenience disputes](https://legalvision.com.au/termination-for-convenience-disputes)
16. [Freshfields, Key clauses: termination](https://www.freshfields.com/en/our-thinking/blogs/a-fresh-take/key-clauses-termination-102o3pg)
17. [Morgan Lewis, Termination assistance and exit rights](https://morganlewis.com/blogs/sourcingatmorganlewis/2015/12/contract-corner-termination-provisions-termination-assistance-and-exit-rights)
18. [Beancount, Distribution agreements: sell-off periods (2026)](https://beancount.io/blog/2026/10/13/distribution-agreements-exclusive-territory-quotas-map-trademark-termination-guide)
19. [ABA Business Law Today, Covenants not to compete: Delaware law](https://www.americanbar.org/groups/business_law/resources/business-law-today/2024-october/covenants-not-compete-current-state-delaware-law)
20. [Epstein Becker Green, Sale-of-business restrictive covenants (2026)](https://www.ebglaw.com/commercial-litigation-update/protecting-purchased-goodwill-sale-of-business-restrictive-covenants-under-national-scrutiny)
21. [Haynes Boone, Enforceability of non-compete clauses](https://www.haynesboone.com/news/publications/hb-technology-contracts-litigation-update-vol-1.pdf)
22. [UpCounsel, Exclusivity clause](https://upcounsel.com/exclusivity-clause)
23. [FTC, Exclusive dealing or requirements contracts](https://www.ftc.gov/node/27566)
24. [Morgan Lewis, Keeping options open when going exclusive](https://www.morganlewis.com/blogs/sourcingatmorganlewis/2024/09/keeping-options-open-when-going-exclusive)
25. [King & Spalding, Take-or-pay contracts](https://www.kslaw.com/blog-posts/key-considerations-energy-take-pay-contracts)
26. [Sprintlaw, Minimum purchase commitments](https://sprintlaw.co.uk/articles/minimum-purchase-commitments/)
27. [LegalSifter, IP clause risk](https://www.legalsifter.com/blog/intellectual-property-clause-risk-mitigation)
28. [gc.ai, IP assignment and ownership clause](https://gc.ai/clauses/intellectual-property)
29. [Sidley, Change of control](https://www.sidley.com/en/insights/publications/2020/07/change-of-control)
30. [Sprintlaw, Change in control clauses in tech contracts](https://sprintlaw.co.uk/articles/change-in-control-clauses-in-uk-saas-and-technology-contracts/)
31. [UpCounsel, Consent to assignment](https://upcounsel.com/consent-to-assignment)
32. [gc.ai, Assignment clause](https://gc.ai/clauses/assignment.md)
33. [Shumaker, Venue, governing law and arbitration clauses](https://www.shumaker.com/insight/client-alert-dont-let-boilerplate-decide-the-fight-venue-governing-law-arbitration-and-mediation-clauses-for-florida-businesses/)
34. [CASRAI, Governing law and venue clauses in vendor contracts](https://casrai.org/guides/governing-law-and-venue-clauses-vendor-contracts)
35. [McLane Middleton, Forum selection clauses](https://www.mclane.com/?p=14593)
36. [University of California, Minimum insurance requirements](https://riskadvisory.ucsf.edu/node/236)
37. [City of Sierra Madre, Insurance limits by risk level](https://www.sierramadreca.gov/leadership-transparency/departments/human-resources/insurance-requirements/)
