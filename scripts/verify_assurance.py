"""Independently verify the shadow artifact, rather than equating a hold with CI failure."""
import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(report, frozen):
    days = report["days"]
    require([day["day"] for day in days] == list(range(1, 91)), "expected days 1 through 90")
    require(report["stored_items"] == 5400, "distinct event count mismatch")
    for day in days:
        require(sum(day["arms"][arm]["items"] for arm in "AB") == 60, "daily denominator mismatch")
        require(not day["provider_calls"] or day["model_enabled"], "disabled model received traffic")
        require(day["provider_calls"] <= day["always_on"]["calls"], "counterfactual call count mismatch")
    for arm in "AB":
        for key, total in report["arm_totals"][arm].items():
            require(sum(day["arms"][arm].get(key, 0) for day in days) == total, f"arm {arm} {key} mismatch")
    require(sum(report["simulated_feedback_by_category"].values()) == report["feedback_events"],
            "feedback denominator mismatch")
    require(all(report["defensive_fixtures"].values()), "defensive adversarial fixture failed")
    history = report["historical_replay"]["groups"]
    flair = history["published_FLAIR_R4_finetuned"]
    require(flair["high_error"] == 2 and flair["A_missed_high_error"] == 2
            and flair["B_missed_high_error"] == 0, "published natural failure controls do not reconcile")
    require(report["release_decision"] == ("ready_for_human_review" if all(report["gates"].values()) else "hold"),
            "rollout decision does not match gates")
    require(report == frozen, "shadow replay differs from checked-in evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    frozen = root / "research" / "assurance" / "shadow-90d.json"
    verify(json.loads(args.replay.read_bytes()), json.loads(frozen.read_bytes()))
    print("90-day shadow report, totals, defensive checks, and historical controls reconciled.")


if __name__ == "__main__":
    main()
