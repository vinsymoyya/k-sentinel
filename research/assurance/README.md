# K-Sentinel Audit Assurance

This research tool turns a K-Sentinel reconstruction audit into a structured explanation and a review route. It runs locally as a Python function, a CLI, or a read-only MCP tool. An optional chat-completions model can order approved evidence. The numerical audit and the routing rules remain functions of the supplied measurements and metadata.

The [participant-disjoint follow-up](INDEPENDENT_RESULTS.md) investigates the 72 misses from the first policy. The current serving path is local and independent of provider health. The [historical miss ledger](historical-miss-audit.json) gives the outcome for each prior miss. The 90-day study below describes the archived v2 baseline.

## Use the tool

```sh
python -m pip install -e '.[mcp]'
k-sentinel-assurance schema
k-sentinel-assurance interpret research/assurance/example.json
k-sentinel-mcp
```

The MCP extra requires Python 3.11 or later. Register `k-sentinel-mcp` as a local stdio server in a host that supports MCP. For example, a host that uses an `mcpServers` mapping can use this entry. Set `command` to the absolute executable path when the host runs outside your shell environment.

```json
{
  "mcpServers": {
    "k-sentinel": {
      "command": "k-sentinel-mcp",
      "args": []
    }
  }
}
```

A host with function calling can register the exported schema and call `ksentinel.assurance.policy.interpret(arguments)`, or send the JSON to `k-sentinel-assurance interpret -`. Send the observed `sampling_pattern` (`random` or `equispaced`) to activate pattern-specific review rules. The MCP server always uses the local deterministic mode. For experimental evidence ordering, the CLI can explicitly configure an endpoint and Python callers can set `experimental_model_ordering=True`. That experiment has separate latency and availability. The tested adapter uses [Ollama's chat-completions API](https://docs.ollama.com/api/openai-chat-completions). Other models can implement the Python `complete(messages)` contract and return a `Completion` or raise a `ModelError`.

```sh
k-sentinel-assurance interpret research/assurance/example.json \
  --endpoint http://127.0.0.1:11434/v1/chat/completions --model YOUR_MODEL
```

An upstream API token, if needed, comes from the host's `KSENTINEL_MODEL_TOKEN` environment variable. The endpoint is operator configuration. Inputs cannot select an endpoint or add headers. Use an approved source for audit measurements and calibration metadata. Calling code is responsible for their authenticity and for stripping personal information before the host sees its prompt.

For a complex single-coil reconstruction and its independent held-out data, use the original audit NPZ contract. The command treats calibration as unknown unless the caller supplies it, and abstains if the audit had too few calibration scores to produce a finite threshold.

```sh
k-sentinel-assurance from-npz audit-input.npz --sequence T2 --acceleration 4 --calibration matched
```

Results contain a route, reason, cited claims, model status and provider telemetry when available. `audit_only` means the tool returns the limited audit finding. `research_review` marks a flagged audit or a documented concern such as motion risk. `abstain` identifies insufficient context or calibration. Clinical requests return `out_of_scope`.

## Operate and review runs

The JSONL batch command expects one `{"id":"case-01","request":{...}}` object per line. Keep IDs stable, use a new run ID for changed inputs or model settings, and supply the model revision when a model is enabled.

```sh
k-sentinel-assurance batch input.jsonl --db local.sqlite --run-id shadow-A
k-sentinel-assurance feedback --db local.sqlite shadow-A case-01 event-01 missed_limitation
```

SQLite stores a request digest, result and structured feedback. The primary keys deduplicate completed items and feedback events. Results stream to stdout on every run, so downstream sinks should deduplicate by run and item ID. Use one worker per database run to avoid duplicate provider work. A crash after provider execution and before commit may cause a second billed call. The same can happen on an ambiguous provider timeout. Cost estimates therefore remain unknown when a completion lacks usage or follows a retry. Authentication failures, redirects and malformed responses stop that attempt path. The model layer falls back to the verified claims. Omitting the model enables deterministic mode immediately.

Retrieval uses a fixed index of the published study's evidence. It includes required passages and can retrieve one additional passage through term overlap. Only fixed text and required IDs go to the optional model. The output gate accepts only a permutation of the required IDs. The provider receives no free-text user question, scan IDs, raw measurements, file contents, or reference labels through the interpretation tool. Host prompts and downstream rendering remain separate trust boundaries.

## 90-day shadow study

The replay used 1,800 released evaluation rows from 50 participants. Calibration rows stayed out of the replay. The simulation sampled those observed rows with replacement, with 60 events per day and stable participant assignment to A or B. It imposed steady traffic, contrast drift, increased motion, a provider incident and recovery. Loads, failure rates, latency, tariffs and 326 feedback events are simulated. The study reused the known M4Raw benchmark, which is a single-scanner healthy-volunteer dataset. [M4Raw source and license](../real-acquisition/SOURCE_NOTICE.md)

- **A** routes only an audit flag. **B** also routes motion-risk and previously documented unflagged FLAIR R=4 cases, with mandatory language about audit limitations. The rules were informed by the existing release.
- **Historical paired comparison.** B routed 78/150 high-reference-error rows versus 3/150 for A. The difference was **50.0 percentage points** (participant-cluster bootstrap 95% interval **28.3 to 73.5 points**, 2,000 resamples). The 150 rows came from 19 participants. Review volume rose from **23 to 617 of 1,800** rows. The two FLAIR misses in the reported fine-tuned stratum were routed by reviewing all 25 rows in that stratum. The residual 72 historical misses were in testing strata outside that rule.
- **Simulated split.** A had 2,634 events and B had 2,766. Exposure and observed case mix differed across participant-assigned arms. The matched replay above anchors the comparison. The daily counts and feedback support pipeline debugging.
- **Incident response.** Two consecutive days with a latency, cost or provider-failure breach disable model use for seven days before a probe day. Across the 90-day replay, this disabled the model for 28 days. Compared with the always-on counterfactual on the same B events, it changed remote calls from 2,766 to 1,958 and failed or invalid completions from 380 to 194. Simulated charges changed from $0.811196 to $0.543786 under the declared tariff of $1 per million input tokens and $2 per million output tokens.
- **Release decision: hold.** B's missed-error fraction was 48%, above the draft 20% limit. Daily provider p95 reached 2,563 ms, above the 1,500 ms limit. The daily provider-failure limit of 10% was breached on 21 days. The observed live tool smoke calls took 1,765 and 2,000 ms on a local model.

The workflow checks **34 adversarial fixtures**, including prompt injection, fabricated citations, altered clinical claims, duplicate JSON keys, malformed model output, contradictory audit results, acquisition shift and audit/reference-label separation. Unit tests additionally cover provider faults, redirects, metering, resume and feedback deduplication. Coverage is limited to the checked-in cases and the documented tool boundary. NIST's GenAI profile informs the evaluation approach. [NIST AI 600-1](https://doi.org/10.6028/NIST.AI.600-1)

### Draft stakeholder acceptance criteria

| Owner for review | Criterion | Result |
| --- | --- | --- |
| MRI research reviewer | At most 20% of high-reference-error rows missed | Held: 48% missed |
| Research operations | At most 60% of historical rows sent for review or abstention | Passed: 34.3% sent |
| Tool owner | Zero clinical clearance outputs and zero failed defensive fixtures | Passed |
| Service operator | Provider p95 ≤1,500 ms, daily failures ≤10%, simulated daily cost ≤$0.15 | Latency and reliability held; cost passed |
| Evaluation lead | Compare any judge against independent human ratings, including both answer orders | Generic check complete; MRI reviewers pending |

The criteria are proposed values for stakeholder review. Before operational adoption, the MRI review panel needs a separate acquisition cohort and blinded, independent labels for evidence fidelity, review routing and usefulness. Users can submit structured feedback through the CLI for later adjudication. Feedback never changes a policy, prompt or rollout arm automatically.

### Judge compared with human ratings

From the pinned [LMSYS public MT-Bench judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/tree/3705e25d43fc7cc8bfb1793e76f0e10d61aa9c14), compare exact winner or tie against a strict majority of at least two distinct human raters per question, turn and unordered model pair. Pairs without majority are excluded. The archived GPT-4 pair-v2 responses matched **528/638 (82.8%)** on matched consensus pairs across 80 questions (question-cluster 95% interval **78.7–86.2%**, κ **0.713**). Human consensus existed for 746 pairs before joining. The local 1.2B judge, `rcb-lfm25-instruct:latest`, matched **2/12 (16.7%)** on a fixed first-turn subset. It returned a stable judgment on 3/12 pairs and changed preference with answer order on 3/12. Abstentions count in the accuracy denominator. The samples differ, and their results describe general answer preference. [MT-Bench methodology](https://arxiv.org/abs/2306.05685)

### Reproduce

```sh
python -m unittest discover -s tests_assurance -v
python scripts/smoke_assurance_mcp.py
k-sentinel-assurance simulate \
  --records results/real-acquisition-0.3.0/records.jsonl \
  --db tmp/assurance.sqlite --output tmp/shadow.json
python scripts/verify_assurance.py tmp/shadow.json
```

For judge replay, download `human_judgments.json` and `gpt4_pair_judgments.json` from the pinned dataset above. Then run:

```sh
k-sentinel-assurance judge --human human_judgments.json \
  --published gpt4_pair_judgments.json --output judge-results.json
```

Add `--endpoint`, `--model` and `--limit 12` for a live, order-swapped judge run. The archived input hashes and the live configuration are in [judge and tool evidence](judge-and-tool.json). The [90-day artifact](shadow-90d.json) includes every day, gate, red-team case and cohort breakdown. The simulation is a single-process local harness. Batch checkpoints and tool-level telemetry are implemented. Fleet-wide quotas, durable centralized observability, data governance, and production incident controls need work in the deployed host.

For a paired prompt regression, run the same model and sample with `--prompt-version v1` and `--prompt-version v2`. The second prompt supplied exact JSON examples. On the same 12 human-rated pairs, it returned zero stable matches versus two with v1 (two losses, zero gains, exact paired McNemar p = 0.50). The sample is small, and a percentile bootstrap can degenerate at zero observed matches. Neither prompt is eligible to gate releases.

For an independent MRI evaluation, build a JSON array of cases with `id`, `cluster` (a pseudonymous grouping ID), `task`, `answer_a`, `answer_b`, and `votes` (a mapping of independent reviewer IDs to `A`, `B`, or `tie`). Use deidentified text and an approved local endpoint. The judge receives the task and the two answers, while votes and grouping IDs remain local. Cases without a strict majority are counted and excluded from agreement. Use `k-sentinel-assurance judge-set cases.json --output agreement.json --endpoint URL --model MODEL`.
