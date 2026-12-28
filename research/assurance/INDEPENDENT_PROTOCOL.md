# Participant-disjoint replay protocol

This follow-up examines the 72 unflagged high-reference-error rows left outside the first assurance policy. The original paper's thresholds and its 90-day simulation remain the baseline.

## Development and lock

The development set is the 1,800 evaluation rows released with K-Sentinel v0.3.0. The label is the original stratum-specific high RSS reference NRMSE. One volunteer contributes repeated acquisitions, patterns, accelerations and methods. The independent unit is the volunteer.

Preserve v2 routes, and add manual research review for FLAIR R2 and R8 under both supported sampling patterns, and for equispaced T2 R2. This selects condition families seen to miss cases in the development set, while limiting review volume to 60%. No cutoff, model weights or evidence claims are learned from the new cohort. Calls to an LLM for formatting are excluded from ordinary serving. Preserve the previous 20% maximum missed-error fraction and 60% maximum review fraction.

## Source and reproducibility

Select 20 volunteers among complete cases for T2 repeats 1 and 2 and FLAIR repeat 1 in the official M4Raw training partition. Exclude every volunteer ID from the original K-Sentinel manifest, including its fine-tuning, calibration, test and motion-risk cohorts. Select by the pinned hash ordering in the manifest. The upstream training partition is used as an independent holdout for this project. This is participant independence within the same source and scanner.

Use the same three slices, support-aware retrospective random and equispaced R2/R4/R8 masks, eight audit columns, frozen seed-11 phantom CNN, recorded fine-tuned CNN, and zero-fill baseline as the original experiment. Use only published calibration scores and error cutoffs per sequence, acceleration, pattern and reconstruction. The source RSS reconstruction defines a comparison proxy. Unsupported anatomy or clinical safety requires separate evidence.

The selection command downloads the pinned metadata if it is absent. Use Python with the project's `learned`, `real` and `mcp` extras installed.

```sh
python scripts/build_independent_assurance.py select --metadata metadata --manifest tmp/independent-manifest.json
python scripts/build_independent_assurance.py fetch --manifest tmp/independent-manifest.json --data tmp/independent-mri
python scripts/build_independent_assurance.py score --manifest tmp/independent-manifest.json --data tmp/independent-mri --output tmp/independent-records.jsonl
k-sentinel-assurance replay-independent --records tmp/independent-records.jsonl --output tmp/independent-shadow.json
python scripts/verify_independent_assurance.py tmp/independent-shadow.json
python scripts/benchmark_assurance_serving.py --records tmp/independent-records.jsonl --output tmp/mcp-serving.json
```

The [manifest](independent-manifest.json) pins the [public data revision](https://huggingface.co/datasets/mylyu/M4Raw_brain/tree/46cb84455c0d6653b3b4afe27d56b10fbd4cd424), every source SHA-256, and the original manifest digest. The M4Raw data are CC BY 4.0. Only derived numerical evidence and source pointers are distributed here. Cite [Lyu et al., Scientific Data](https://doi.org/10.1038/s41597-023-02181-4).

## Endpoints and stress test

Compare the previous and candidate routes on every matched row. Estimate the recall difference with a 2,000-resample percentile bootstrap grouped by participant. Report the count of participants with at least one high-error row. Table strata describe benchmark conditions and are exploratory. List each prior miss and its new route. Review volume is a workload proxy.

Sample 60 matched events per day for 90 days. Stress conditions are mixed load, a FLAIR-heavy phase, R8, provider outage, provider degradation, and recovery. The synthetic 10–40 ms host time is a scenario assumption. Use the local MCP wall-clock test for observed latency. Log prior provider failures separately from served-response validity because the synchronous path also returned fallback text. The candidate never invokes the unavailable provider in the stress replay. Aggregate results report benchmark routing and provider isolation rather than prospective outcomes or clinical validation.

The synchronous provider counterfactual charges all requests and counts timeout, throttling and malformed-output fixtures using a fixed seed. It describes what goes wrong when experimental ordering sits in the serving path. The production-default tool eliminates that dependency. Explicit CLI endpoint use and LLM judging still inherit the provider's reliability.

As a separate exploratory measurement, compare original and fused RSS NRMSE for the 72 historical misses. Fusion consumes the same eight held-out columns used by the original audit. An independent check of the fused candidate requires an additional held-out partition and a new calibration. Crossing the original reference-error cutoff after fusion describes an observed benchmark change only.
