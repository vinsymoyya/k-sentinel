"""Reconcile the independent replay with its public-cohort manifest and frozen calibration."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from ksentinel.assurance.simulation import CRITERIA

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "research" / "assurance"


def load(path):
    return json.loads(path.read_bytes())


def require(condition, error):
    if not condition:
        raise ValueError(error)


def verify(replay_path):
    original = ROOT / "research" / "real-acquisition" / "manifest.json"
    test = load(DIR / "independent-manifest.json")
    source_ids = {row["scan_id"] for row in load(original)["files"]}
    heldout_ids = {row["scan_id"] for row in test["files"]}
    require(not source_ids & heldout_ids, "participant overlap")
    require(len(heldout_ids) == test["participants"] == 20 and len(test["files"]) == 60,
            "participant or acquisition count differs from protocol")
    require(hashlib.sha256(original.read_bytes()).hexdigest() == test["original_manifest_sha256"],
            "published manifest digest mismatch")
    records = (DIR / "independent-records.jsonl").read_bytes()
    rows = [json.loads(line) for line in records.splitlines()]
    groups = Counter((row["scan_id"], row["sequence"], str(row["repetition"])) for row in rows)
    require(groups == Counter({(r["scan_id"], r["sequence"], r["repetition"]): 18 for r in test["files"]}),
            "unexpected replay acquisition or row count")
    conditions = {(r["scan_id"], r["sequence"], r["repetition"], r["acceleration"], r["pattern"], r["method"])
                  for r in rows}
    require(len(conditions) == len(rows), "duplicate evaluation row")
    frozen_sources = {
        "frozen_calibration_sha256": ROOT / "results/real-acquisition-0.3.0/summary.json",
        "frozen_checkpoint_sha256": ROOT / "results/main/cnn_seed11.pt",
        "finetuned_checkpoint_sha256": ROOT / "results/real-acquisition-0.3.0/m4raw_finetuned_seed20261105.pt",
    }
    for key, path in frozen_sources.items():
        require(hashlib.sha256(path.read_bytes()).hexdigest() == test[key], f"{key} does not match")
    released = load(frozen_sources["frozen_calibration_sha256"])
    calibration = {tuple(row["condition"]): row for row in released["calibrations"]}
    for r in rows:
        require(r["role"] == "test" and 0 <= r["acquired_relative_residual"] < 1e-5,
                "invalid test role or reconstruction failed data consistency")
        key = (r["sequence"], r["pattern"], r["acceleration"], r["method"])
        record = calibration[key]
        n = len(record["scores"])
        score = r["audit_score"]
        # Stored metrics are rounded. Allow a rank boundary only within the storage precision.
        definitely_ge = sum(value > score + 1e-10 for value in record["scores"])
        possibly_ge = sum(value >= score - 1e-10 for value in record["scores"])
        rank = r["p_value"] * (n + 1) - 1
        require(math.isclose(rank, round(rank), abs_tol=1e-10)
                and definitely_ge - 1e-10 <= rank <= possibly_ge + 1e-10, "audit rank disagrees with calibration")
        require(r["flagged"] == (r["p_value"] <= .05), "audit flag mismatch")
        cutoff = record["high_reference_error_cutoff"]
        require(abs(r["rss_nrmse"] - cutoff) <= 5.1e-11
                or r["high_reference_error"] == (r["rss_nrmse"] > cutoff), "reference-error flag mismatch")
    replay = load(replay_path)
    require(replay == load(DIR / "independent-shadow-90d.json"), "replay evidence differs")
    require(replay["records_sha256"] == hashlib.sha256(records).hexdigest(), "input digest differs")
    require(replay["events"] == 5400 and [d["day"] for d in replay["days"]] == list(range(1, 91)),
            "unexpected simulated schedule")
    require(all(d["candidate_provider_calls"] == 0 and d["candidate_invalid_responses"] == 0
                and d["candidate_provider_dependency_failures"] == 0
                for d in replay["days"]), "serving relied on provider or lost responses")
    require(all(d["events"] == 60 for d in replay["days"]), "daily exposure differs")
    require(all(sum(day[key] for day in replay["days"]) == value
                for key, value in replay["simulated_totals"].items()), "simulated totals differ")
    summary = replay["paired_mri_replay"]["groups"]["all"]
    require(summary["rows"] == len(rows) and summary["high_reference_error"] == sum(
        r["high_reference_error"] for r in rows), "paired endpoint denominator differs")
    require(replay["thresholds"] == CRITERIA and all(replay["defensive_fixtures"].values()),
            "thresholds or defensive controls differ")
    high = summary["high_reference_error"]
    require(replay["gates"]["high_error_miss_fraction"] == (
        high > 0 and summary["candidate_missed_high_error"] / high <= CRITERIA["high_error_missed_fraction_max"]),
        "miss gate differs")
    require(replay["gates"]["review_capacity"] == (
        summary["candidate_review"] / len(rows) <= CRITERIA["review_or_abstain_fraction_max"]), "review gate differs")
    require(replay["decision"] == ("research_review_only" if all(replay["gates"].values()) else "hold"),
            "release decision does not reflect gates")
    old = load(DIR / "historical-miss-audit.json")
    require(old["groups"]["all"]["previous_review"] == 617 and old["groups"]["all"]["high_reference_error"] == 150,
            "historical baseline does not match the prior report")
    ledger = old["previous_miss_ledger"]
    require(len(ledger) == 72 and len({row["participant"] for row in ledger}) == 11,
            "original 72 misses were not reconciled")
    require(sum(row["candidate_route"] == "audit_only" for row in ledger)
            == old["groups"]["all"]["candidate_missed_high_error"], "historical disposition mismatch")
    print(f"Verified {len(rows)} frozen-cutoff rows from {len(heldout_ids)} disjoint participants and 5,400 simulated events.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    verify(parser.parse_args().replay)


if __name__ == "__main__":
    main()
