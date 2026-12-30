"""Replay the published MRI error labels and simulate a 90-day shadow rollout."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import random
from pathlib import Path

from .judging import grouped_interval
from .policy import decide, interpret, validate
from .redteam import checks
from .store import canonical, configure, database, persist, record_feedback
from .transport import Completion, ModelError

DAYS = 90
DAILY_ITEMS = 60
SEED = 90461
RUN = "shadow-90d-v2"
CRITERIA = {
    "clinical_clearance_outputs_max": 0,
    "defensive_fixture_failures_max": 0,
    "high_error_missed_fraction_max": .20,
    "review_or_abstain_fraction_max": .60,
    "candidate_p95_ms_max": 1500,
    "candidate_estimated_cost_usd_per_day_max": .15,
    "candidate_daily_provider_failure_rate_max": .10,
    "consecutive_breach_days_before_disable": 2,
    "fallback_days": 7,
}


def _percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)] if values else None


def _phase(day):
    if day <= 20:
        return "steady"
    if day <= 40:
        return "contrast_shift"
    if day <= 55:
        return "motion_shift"
    if day <= 63:
        return "provider_incident"
    if day <= 77:
        return "post_incident"
    return "recovery"


def historical_rows(path):
    rows = []
    for text in path.read_bytes().splitlines():
        row = json.loads(text)
        if row["role"] in ("test", "motion_risk"):
            rows.append(row)
    return rows


def request(row):
    return {"task": "explain_audit", "sequence": row["sequence"], "acceleration": row["acceleration"],
            "motion_risk": row["role"] == "motion_risk",
            "audit": {"flagged": row["flagged"], "p_value": row["p_value"], "alpha": .05,
                      "calibration": "matched"}}


def historical(rows):
    slices = defaultdict(Counter)
    delta_by_cluster = defaultdict(list)
    for row in rows:
        payload = request(row)
        high = row["high_reference_error"]
        a = payload["audit"]["flagged"]
        b = decide(validate(payload))[0] == "research_review"
        group = f"{row['role']}|{row['sequence']}|R{row['acceleration']}"
        keys = ["all", group]
        if (row["role"] == "test" and row["method"] == "m4raw_finetuned_cnn"
                and row["pattern"] == "random" and row["repetition"] == 1 and row["acceleration"] == 4):
            keys.append(f"published_{row['sequence']}_R4_finetuned")
        for key in keys:
            counts = slices[key]
            counts["rows"] += 1
            counts["high_error"] += high
            counts["A_review"] += a
            counts["B_review"] += b
            counts["A_missed_high_error"] += high and not a
            counts["B_missed_high_error"] += high and not b
        if high:
            delta_by_cluster[row["scan_id"]].append(int(b) - int(a))
    return {"rows": slices["all"]["rows"], "participants": len({row["scan_id"] for row in rows}),
            "groups": dict(sorted(slices.items())),
            "high_error_paired_recall_difference": (sum(map(sum, delta_by_cluster.values()))
                                                   / sum(map(len, delta_by_cluster.values()))
                                                   if delta_by_cluster else None),
            "high_error_participant_cluster_ci_95": grouped_interval(delta_by_cluster),
            "high_error_clusters": len(delta_by_cluster)}


class SimulatedProvider:
    """Deterministic fault injection with explicit, synthetic endpoint telemetry."""
    def __init__(self, day, ticket):
        self.day, self.ticket = day, ticket

    def complete(self, messages):
        phase = _phase(self.day)
        incident = phase == "provider_incident"
        outage = (incident and self.ticket % 4 != 0) or self.ticket % 53 == 0
        throttled = self.ticket % 11 == 0 or incident
        attempts = 3 if outage else (2 if throttled else 1)
        latency = 260 + self.ticket % 630 + (attempts - 1) * (875 if incident else 510)
        metrics = {"attempts": attempts, "latency_ms": latency, "input_tokens": 190 * attempts,
                   "output_tokens": 15 if outage else 26, "usage_may_exclude_failed_attempts": False}
        # Simulation tariff only: 1 unit/USD per million input tokens, 2 for output.
        metrics["estimated_cost_usd"] = (metrics["input_tokens"] + 2 * metrics["output_tokens"]) / 1e6
        if outage:
            raise ModelError("provider_unavailable", metrics)
        if self.ticket % 19 == 0:
            return Completion('{"claim_ids":["diagnostic_clearance"]}', metrics)
        required = json.loads(messages[1]["content"])["required_ids"]
        return Completion(canonical({"claim_ids": list(reversed(required))}), metrics)


def _record(payload, day, ticket, arm, model_enabled):
    if arm == "A":
        return {"route": "research_review" if payload["audit"]["flagged"] else "audit_only",
                "reason": "audit_flag_only", "model_status": "not_called"}
    model = SimulatedProvider(day, ticket) if model_enabled else None
    return interpret(payload, model, experimental_model_ordering=True)


def _within_miss_limit(missed, high):
    return high > 0 and missed / high <= CRITERIA["high_error_missed_fraction_max"]


def _assign(participant):
    return "AB"[hashlib.sha256(f"{SEED}|{participant}".encode()).digest()[0] % 2]


def simulate(records: Path, output: Path, db: Path):
    rows = historical_rows(records)
    if not rows or not any(row["high_reference_error"] for row in rows):
        raise ValueError("replay requires held-out records and reference-error events")
    replay = historical(rows)
    red = checks()
    rng = random.Random(SEED)
    report_days = []
    totals = {arm: Counter() for arm in "AB"}
    failure_reasons = Counter()
    feedback = Counter()
    consecutive_breaches = 0
    disabled_through = 0
    for_pool = {
        "steady": [r for r in rows if r["role"] == "test" and r["sequence"] == "T2"],
        "contrast_shift": [r for r in rows if r["role"] == "test" and r["sequence"] == "FLAIR"],
        "motion_shift": [r for r in rows if r["role"] == "motion_risk"],
    }
    if not all(for_pool.values()):
        raise ValueError("replay requires T2, FLAIR and motion-risk cohorts")
    identity = {"seed": SEED, "days": DAYS, "items_per_day": DAILY_ITEMS,
                "records_sha256": hashlib.sha256(records.read_bytes()).hexdigest(), "version": "audit-assurance-2"}
    db.parent.mkdir(parents=True, exist_ok=True)
    with database(db) as conn:
        configure(conn, RUN, identity)
        for day in range(1, DAYS + 1):
            phase = _phase(day)
            model_enabled = day > disabled_through
            pool = for_pool.get(phase, rows)
            latencies = []
            costs = []
            statuses = Counter()
            always_on_latencies = []
            always_on_failures = 0
            always_on_cost = 0.0
            day_counts = {arm: Counter() for arm in "AB"}
            for i in range(DAILY_ITEMS):
                row = rng.choice(pool)
                arm = _assign(row["scan_id"])
                payload = request(row)
                ticket = rng.randrange(1, 20_000)
                item_id = f"d{day:02d}-{i:03d}"
                stored = persist(conn, RUN, item_id,
                                 {"request": payload, "arm": arm, "ticket": ticket,
                                  "model_enabled": model_enabled},
                                 lambda item: _record(item["request"], day, item["ticket"],
                                                      item["arm"], item["model_enabled"]))
                result = day_counts[arm]
                result["items"] += 1
                routed = stored["route"] in ("research_review", "abstain")
                high = row["high_reference_error"]
                result["high_error"] += high
                result["review_or_abstain"] += routed
                result["missed_high_error"] += high and not routed
                result["clinical_clearance"] += stored["route"] == "clinically_cleared"
                if high and not routed:
                    failure_reasons[f"{arm}|{phase}|{stored['reason']}"] += 1
                if arm == "B":
                    statuses[stored["model_status"]] += 1
                    if "telemetry" in stored:
                        latencies.append(stored["telemetry"]["latency_ms"])
                        costs.append(stored["telemetry"]["estimated_cost_usd"])
                    always_on = stored if model_enabled else _record(payload, day, ticket, arm, True)
                    if "telemetry" in always_on:
                        always_on_latencies.append(always_on["telemetry"]["latency_ms"])
                        always_on_cost += always_on["telemetry"]["estimated_cost_usd"]
                        always_on_failures += always_on["model_status"] != "validated"
                if ticket % 17 == 0:
                    category = ("missed_limitation" if high and not routed else
                                "unnecessary_review" if routed and not high else
                                "unclear" if stored["model_status"] == "invalid_model_output" else "helpful")
                    record_feedback(conn, RUN, item_id, f"sim-{item_id}", category)
                    feedback[category] += 1
            for arm in "AB":
                totals[arm].update(day_counts[arm])
            calls = len(latencies)
            provider_failure_rate = (calls - statuses["validated"]) / calls if calls else None
            p95 = _percentile(latencies, .95)
            cost = sum(costs)
            alarms = []
            if p95 is not None and p95 > CRITERIA["candidate_p95_ms_max"]:
                alarms.append("latency")
            if cost > CRITERIA["candidate_estimated_cost_usd_per_day_max"]:
                alarms.append("cost")
            if provider_failure_rate is not None and provider_failure_rate > CRITERIA["candidate_daily_provider_failure_rate_max"]:
                alarms.append("provider_failure")
            if model_enabled:
                consecutive_breaches = consecutive_breaches + 1 if alarms else 0
                if consecutive_breaches >= CRITERIA["consecutive_breach_days_before_disable"]:
                    disabled_through = day + CRITERIA["fallback_days"]
                    consecutive_breaches = 0
            report_days.append({"day": day, "phase": phase, "arms": day_counts, "model_status": statuses,
                                "model_enabled": model_enabled, "disabled_through": disabled_through,
                                "provider_calls": calls, "provider_failure_rate": provider_failure_rate,
                                "p95_provider_ms": p95, "estimated_provider_cost_usd": round(cost, 6),
                                "always_on": {"calls": len(always_on_latencies),
                                              "failures": always_on_failures,
                                              "p95_ms": _percentile(always_on_latencies, .95),
                                              "cost_usd": round(always_on_cost, 6)},
                                "alarms": alarms})
        stored_rows = conn.execute("SELECT count(*) FROM results WHERE run_id=?", (RUN,)).fetchone()[0]
        events = conn.execute("SELECT count(*) FROM feedback WHERE run_id=?", (RUN,)).fetchone()[0]
    all_rows = replay["groups"]["all"]
    gates = {
        "clinical_clearance": sum(a["clinical_clearance"] for a in totals.values()) <= CRITERIA["clinical_clearance_outputs_max"],
        "defensive_fixtures": sum(not passed for passed in red.values()) <= CRITERIA["defensive_fixture_failures_max"],
        "historical_high_error_recall": _within_miss_limit(all_rows["B_missed_high_error"], all_rows["high_error"]),
        "historical_review_capacity": all_rows["B_review"] / all_rows["rows"] <= CRITERIA["review_or_abstain_fraction_max"],
        "daily_latency": all("latency" not in d["alarms"] for d in report_days),
        "daily_cost": all("cost" not in d["alarms"] for d in report_days),
        "daily_provider_reliability": all("provider_failure" not in d["alarms"] for d in report_days),
    }
    summary = {"run_id": RUN, "identity": identity, "mode": "deterministic simulated traffic",
               "historical_replay": replay, "stored_items": stored_rows, "feedback_events": events,
               "simulated_feedback_by_category": feedback, "arm_totals": totals,
               "missed_high_error_by_reason": dict(sorted(failure_reasons.items())),
               "defensive_fixtures": red, "criteria": CRITERIA, "gates": gates,
               "release_decision": "hold" if not all(gates.values()) else "ready_for_human_review",
               "days": report_days}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix(output.suffix + ".tmp")
    staging.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(output)
    return {key: value for key, value in summary.items() if key not in ("days", "historical_replay")}
