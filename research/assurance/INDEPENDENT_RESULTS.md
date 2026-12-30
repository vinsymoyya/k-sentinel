# Independent MRI replay results

**Serving passed. MRI rollout remains on hold.** This follow-up evaluates the fixed routing policy on 1,080 reconstruction rows from 60 actual acquisitions and 20 disjoint M4Raw volunteers, followed by a 5,400-event, 90-day simulation. The new cohort uses the same scanner and study source. Its 97 high-reference-error rows came from five volunteers.

| Paired endpoint | Previous policy | Candidate |
| --- | ---: | ---: |
| Historical error rows missed | 72/150 | 23/150 |
| Historical rows routed for review | 617/1,800 | 1,061/1,800 |
| Holdout error rows missed | 91/97 | 55/97 |
| Holdout rows routed for review | 149/1,080 | 497/1,080 |
| Simulated provider failures or invalid completions | 775/5,400 with synchronous ordering | 0/5,400 on the local path |
| Worst daily simulated p95 latency | 2,599 ms provider path | 40 ms under the synthetic host budget |

Holdout recall improved by **37.1 percentage points** (participant-cluster bootstrap 95% interval **26.3 to 60.0 points**). The interval conditions on the fixed test acquisition settings, reconstruction models and calibration. Only five volunteers contributed high-error rows. The candidate sent 46.0% of holdout rows to review, below the 60% review limit. It missed 56.7% of high-error rows, above the unchanged 20% limit. All 55 misses occurred in T2. They spanned random R2, R4 and R8 and equispaced R4 and R8. Using these results to revise the rule would require a new evaluation cohort.

The [historical ledger](historical-miss-audit.json) tracks each of the 72 original misses. The routing change captured 49 and left 23 across three T2 strata. In an exploratory reconstruction comparison, adding the eight audit columns lowered RSS reference error for all 72 (mean change −0.01783) and each moved below its original unfused cutoff. On the holdout, fusion also lowered RSS error for all 91 prior-policy misses (mean change −0.01693). Those measurements were consumed in fusion, so they cannot independently verify the fused image. The current policy does not promote fusion to an automatic release decision.

The default serving request no longer depends on a model endpoint. The explicit experimental ordering and judge commands still use a provider. The [local MCP benchmark](independent-mcp-serving.json) measured **240/240 valid responses**, zero provider attempts, **10.771 ms p95**, and **16.634 ms maximum** over sequential warm requests on Windows. The 90-day paired simulation exercised provider outage and degradation with zero candidate provider calls or invalid responses. Its latency is synthetic, and the local benchmark measures warm stdio round trips. Neither measures startup, a remote deployment, or concurrent load.

The [protocol](INDEPENDENT_PROTOCOL.md), [manifest](independent-manifest.json), [holdout rows](independent-records.jsonl) and [90-day replay](independent-shadow-90d.json) record selection, frozen cutoffs, cohort and phase counts, and the resulting hold. The [historical study](README.md) records v2 results.
