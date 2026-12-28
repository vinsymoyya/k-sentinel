"""Replay frozen MRI rows and compare the former provider path with local serving."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from .judging import grouped_interval
from .policy import VERSION, interpret
from .redteam import checks
from .simulation import CRITERIA, _percentile, historical_rows, request

SEED = 381125
DAYS = 90
ITEMS = 60


def route_pair(row):
    base = request(row)
    # The v2 route used no sampling metadata and the same other decision branches.
    old = interpret(base)
    current = interpret(base | {"sampling_pattern": row["pattern"]})
    return old, current


def routed(result):
    return result["route"] in {"research_review", "abstain"}


def compare(rows, calibration=None):
    slices = defaultdict(Counter)
    delta = defaultdict(list)
    miss_participants = set()
    failure_cases = []
    fusion_delta = []
    fusion_crossings = 0
    for row in rows:
        old, new = route_pair(row)
        high = row["high_reference_error"]
        old_routed, new_routed = routed(old), routed(new)
        key = f"{row['sequence']}|R{row['acceleration']}|{row['pattern']}"
        if high:
            delta[row["scan_id"]].append(int(new_routed) - int(old_routed))
        if high and not old_routed:
            miss_participants.add(row["scan_id"])
            failure_cases.append({"participant": row["scan_id"], "sequence": row["sequence"],
                                  "repetition": row["repetition"], "acceleration": row["acceleration"],
                                  "pattern": row["pattern"], "method": row["method"],
                                  "audit_p_value": row["p_value"], "rss_nrmse": row["rss_nrmse"],
                                  "old_route": old["route"], "candidate_route": new["route"],
                                  "candidate_reason": new["reason"],
                                  "fused_rss_nrmse": row["fused_rss_nrmse"]})
            fusion_delta.append(row["fused_rss_nrmse"] - row["rss_nrmse"])
            if calibration is not None:
                key_cal = (row["sequence"], row["pattern"], row["acceleration"], row["method"])
                fusion_crossings += row["fused_rss_nrmse"] <= calibration[key_cal]
        for group in ("all", key):
            counts = slices[group]
            counts["rows"] += 1
            counts["high_reference_error"] += high
            counts["previous_review"] += old_routed
            counts["candidate_review"] += new_routed
            counts["previous_missed_high_error"] += high and not old_routed
            counts["candidate_missed_high_error"] += high and not new_routed
    all_rows = slices["all"]
    return {"participants": len({row["scan_id"] for row in rows}),
            "high_error_participants": len(delta),
            "previous_miss_participants": len(miss_participants),
            "groups": dict(sorted(slices.items())),
            "paired_recall_difference": (
                (all_rows["previous_missed_high_error"] - all_rows["candidate_missed_high_error"])
                / all_rows["high_reference_error"] if delta else None),
            "participant_cluster_bootstrap_95_ci": grouped_interval(delta),
            "exploratory_fusion_among_prior_misses": {
                "rows": len(fusion_delta), "rows_with_lower_rss_nrmse": sum(value < 0 for value in fusion_delta),
                "mean_rss_nrmse_change": sum(fusion_delta) / len(fusion_delta) if fusion_delta else None,
                "rows_below_original_unfused_cutoff": fusion_crossings if calibration is not None else None,
                "requires_a_separate_audit_after_fusion": True,
            },
            "previous_miss_ledger": failure_cases}


def phase(day):
    if day <= 20:
        return "mixed"
    if day <= 40:
        return "flair_shift"
    if day <= 55:
        return "higher_acceleration"
    if day <= 63:
        return "provider_outage"
    if day <= 77:
        return "provider_degraded"
    return "recovery"


def previous_dependency(day, ticket):
    """Fixed incident schedule for the old always-on synchronous provider."""
    incident = 56 <= day <= 63
    degraded = 64 <= day <= 77
    failure = (incident and ticket % 4 != 0) or (degraded and ticket % 5 == 0) or ticket % 19 == 0
    retries = 2 if incident and failure else int(ticket % 11 == 0)
    duration = 260 + ticket % 630 + retries * (875 if incident else 510)
    estimated_cost = ((190 * (retries + 1)) + (30 if failure else 52)) / 1e6
    return duration, failure, estimated_cost


class UnavailableProvider:
    def __init__(self):
        self.calls = 0

    def complete(self, _):
        self.calls += 1
        raise AssertionError("local serving invoked the provider")


def replay(records: Path, output: Path):
    rows = historical_rows(records)
    phases = {
        "flair_shift": [row for row in rows if row["sequence"] == "FLAIR"],
        "higher_acceleration": [row for row in rows if row["acceleration"] == 8],
    }
    if not rows or not all(phases.values()):
        raise ValueError("independent replay requires mixed, FLAIR and R8 records")
    rng = random.Random(SEED)
    days = []
    totals = Counter()
    provider = UnavailableProvider()
    for day in range(1, DAYS + 1):
        current_phase = phase(day)
        pool = phases.get(current_phase, rows)
        old_latency = []
        candidate_latency = []
        counts = Counter()
        old_costs = []
        for _ in range(ITEMS):
            row = rng.choice(pool)
            previous, new = route_pair(row)
            result = interpret(request(row) | {"sampling_pattern": row["pattern"]}, provider)
            valid = result == new and result["route"] in {"audit_only", "research_review", "abstain"}
            counts["candidate_invalid_responses"] += not valid
            counts["candidate_provider_dependency_failures"] += result["model_status"] != "not_called"
            counts["high_reference_error"] += row["high_reference_error"]
            for prefix, route in (("previous", previous), ("candidate", result)):
                counts[f"{prefix}_review"] += routed(route)
                counts[f"{prefix}_missed_high_error"] += row["high_reference_error"] and not routed(route)
            ticket = rng.randrange(1, 25000)
            duration, failed, price = previous_dependency(day, ticket)
            old_latency.append(duration)
            counts["previous_provider_failures"] += failed
            old_costs.append(price)
            # Synthetic host budget with jitter, distinct from the wall-clock smoke benchmark.
            candidate_latency.append(10 + ticket % 31)
        totals.update(counts)
        days.append({"day": day, "phase": current_phase, "events": ITEMS, **counts,
                     "previous_provider_calls": ITEMS, "candidate_provider_calls": provider.calls,
                     "previous_p95_ms": _percentile(old_latency, .95),
                     "candidate_p95_ms": _percentile(candidate_latency, .95),
                     "previous_estimated_provider_cost_usd": round(sum(old_costs), 6),
                     "candidate_estimated_provider_cost_usd": 0})
    sample = compare(rows)
    actual = sample["groups"]["all"]
    high = actual["high_reference_error"]
    red = checks()
    gates = {
        "high_error_miss_fraction": high > 0 and actual["candidate_missed_high_error"] / high
        <= CRITERIA["high_error_missed_fraction_max"],
        "review_capacity": actual["candidate_review"] / len(rows) <= CRITERIA["review_or_abstain_fraction_max"],
        "provider_isolation": provider.calls == 0 and totals["candidate_provider_dependency_failures"] == 0,
        "serving_valid_response": totals["candidate_invalid_responses"] == 0,
        "clinical_clearance": all(result["route"] != "clinically_cleared"
                                  for row in rows for result in route_pair(row)),
        "simulated_serving_latency": max(row["candidate_p95_ms"] for row in days)
        <= CRITERIA["candidate_p95_ms_max"],
        "simulated_serving_provider_charge": all(row["candidate_estimated_provider_cost_usd"]
                                                  <= CRITERIA["candidate_estimated_cost_usd_per_day_max"] for row in days),
        "defensive_fixtures": all(red.values()),
    }
    report = {"protocol": "participant-disjoint-m4raw-v1", "policy_version": VERSION,
              "records_sha256": sha256(records.read_bytes()).hexdigest(), "seed": SEED,
              "events": DAYS * ITEMS, "thresholds": CRITERIA, "paired_mri_replay": sample,
              "simulated_totals": totals, "days": days, "defensive_fixtures": red, "gates": gates,
              "decision": "research_review_only" if all(gates.values()) else "hold",
              "assumptions": {"host_latency_ms": "synthetic 10–40 ms, live measurements reported separately",
                              "provider_faults": "simulated; historical synchronous path still returns local fallback",
                              "resampling": "with replacement, same events for both arms"}}
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)
    return {"events": report["events"], "paired_totals": actual, "gates": gates, "decision": report["decision"]}
