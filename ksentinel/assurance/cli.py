"""Command-line integration for local hosts and any LLM that can call tools."""
import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

from .policy import MAX_REQUEST_BYTES, TOOL, VERSION, interpret, strict_json
from .store import FEEDBACK, configure, database, persist, record_feedback
from .transport import ChatEndpoint


def endpoint(args):
    return ChatEndpoint(args.endpoint, args.model, token=os.environ.get("KSENTINEL_MODEL_TOKEN"),
                        timeout=args.timeout, max_tokens=args.max_tokens, price_in=args.price_in,
                        price_out=args.price_out)


def model_args(parser):
    parser.add_argument("--endpoint", help="full chat-completions URL")
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--price-in", type=float, help="USD per million prompt tokens")
    parser.add_argument("--price-out", type=float, help="USD per million completion tokens")


def batch_run(args, model):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run_id):
        raise ValueError("invalid run ID")
    config = {"version": VERSION, "model": args.model, "revision": args.model_revision,
              "endpoint": args.endpoint, "timeout": args.timeout, "max_tokens": args.max_tokens,
              "price_in": args.price_in, "price_out": args.price_out}
    if model and not args.model_revision:
        raise ValueError("record --model-revision for a resumable model run")
    seen = set()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with database(args.db) as conn, args.input.open("rb") as stream:
        configure(conn, args.run_id, config)
        while raw := stream.readline(MAX_REQUEST_BYTES + 1):
            if len(raw) > MAX_REQUEST_BYTES:
                raise ValueError("batch row exceeds request limit")
            record = strict_json(raw)
            if not isinstance(record, dict) or set(record) != {"id", "request"}:
                raise ValueError("batch row must contain id and request")
            item_id = record["id"]
            if (not isinstance(item_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", item_id)
                    or item_id in seen):
                raise ValueError("invalid or repeated batch item ID")
            seen.add(item_id)
            result = persist(conn, args.run_id, item_id, record["request"], lambda item: interpret(
                item, model, experimental_model_ordering=model is not None))
            print(json.dumps({"id": item_id, "result": result}, allow_nan=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="export the function name and JSON Schema")
    tool = sub.add_parser("interpret", help="interpret a JSON request from a file or stdin")
    tool.add_argument("input", help="JSON file or - for stdin")
    model_args(tool)
    audit = sub.add_parser("from-npz", help="run K-Sentinel's numerical audit and interpret the result")
    audit.add_argument("input", type=Path)
    audit.add_argument("--alpha", type=float, default=.05)
    audit.add_argument("--calibration", choices=("matched", "unknown", "shifted"), default="unknown")
    audit.add_argument("--sequence", choices=("T2", "FLAIR", "other", "unknown"), default="unknown")
    audit.add_argument("--acceleration", type=int)
    audit.add_argument("--sampling-pattern", choices=("random", "equispaced", "unknown"), default="unknown")
    audit.add_argument("--motion-risk", action="store_true")
    batch = sub.add_parser("batch", help="resume structured JSONL work from a SQLite checkpoint")
    batch.add_argument("input", type=Path)
    batch.add_argument("--db", type=Path, required=True)
    batch.add_argument("--run-id", required=True)
    batch.add_argument("--model-revision")
    model_args(batch)
    sim = sub.add_parser("simulate", help="run the historical MRI replay and simulated rollout")
    sim.add_argument("--records", type=Path, required=True)
    sim.add_argument("--output", type=Path, required=True)
    sim.add_argument("--db", type=Path, required=True)
    replay = sub.add_parser("replay-independent", help="run the participant-disjoint 90-day evaluation")
    replay.add_argument("--records", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    judge = sub.add_parser("judge", help="compare published and optionally live judges with human votes")
    judge.add_argument("--human", type=Path, required=True)
    judge.add_argument("--published", type=Path, required=True)
    judge.add_argument("--output", type=Path, required=True)
    judge.add_argument("--limit", type=int, default=8)
    judge.add_argument("--prompt-version", choices=("v1", "v2"), default="v1")
    model_args(judge)
    own = sub.add_parser("judge-set", help="compare a model judge with independent human votes on local pairs")
    own.add_argument("input", type=Path)
    own.add_argument("--output", type=Path, required=True)
    own.add_argument("--prompt-version", choices=("v1", "v2"), default="v1")
    model_args(own)
    fb = sub.add_parser("feedback", help="record a deduplicated structured feedback event")
    fb.add_argument("--db", type=Path, required=True)
    fb.add_argument("run_id")
    fb.add_argument("item_id")
    fb.add_argument("event_id")
    fb.add_argument("category", choices=sorted(FEEDBACK))
    args = p.parse_args(argv)
    try:
        if args.command in ("judge", "interpret", "batch") and bool(args.model) != bool(args.endpoint):
            raise ValueError("specify both model and endpoint")
        if args.command == "judge-set" and not (args.endpoint and args.model):
            raise ValueError("specify both model and endpoint for the custom judge")
        if args.command == "schema":
            result = TOOL
        elif args.command == "interpret":
            try:
                if args.input == "-":
                    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
                else:
                    with open(args.input, "rb") as stream:
                        raw = stream.read(MAX_REQUEST_BYTES + 1)
                if len(raw) > MAX_REQUEST_BYTES:
                    raise ValueError("request_too_large")
                payload = strict_json(raw)
            except (ValueError, RecursionError):
                payload = None
            result = interpret(payload, endpoint(args) if args.model else None,
                               experimental_model_ordering=bool(args.model))
        elif args.command == "from-npz":
            import numpy as np
            from ksentinel.audit import audit_reconstruction

            with np.load(args.input, allow_pickle=False) as item:
                measured = audit_reconstruction(*(item[key] for key in (
                    "candidate", "columns", "audit_values", "calibration_scores", "sigma")), alpha=args.alpha)
            payload = {"task": "explain_audit", "sequence": args.sequence, "motion_risk": args.motion_risk,
                       "sampling_pattern": args.sampling_pattern,
                       "audit": {key: measured[key] for key in ("p_value", "flagged", "alpha")}}
            if args.acceleration is not None:
                payload["acceleration"] = args.acceleration
            payload["audit"]["calibration"] = "insufficient" if measured["threshold"] is None else args.calibration
            result = {**interpret(payload), "numerical_audit": measured}
        elif args.command == "batch":
            batch_run(args, endpoint(args) if args.model else None)
            return 0
        elif args.command == "simulate":
            from .simulation import simulate

            result = simulate(args.records, args.output, args.db)
        elif args.command == "replay-independent":
            from .independent import replay

            result = replay(args.records, args.output)
        elif args.command == "judge":
            from .judging import local_agreement, published_agreement
            from hashlib import sha256

            if not 1 <= args.limit <= 100:
                raise ValueError("judge limit must be between 1 and 100")
            human_bytes = args.human.read_bytes()
            published_bytes = args.published.read_bytes()
            human = json.loads(human_bytes)
            published = json.loads(published_bytes)
            result = {"benchmark": "LMSYS MT-Bench human judgments",
                      "human_sha256": sha256(human_bytes).hexdigest(),
                      "published_sha256": sha256(published_bytes).hexdigest(),
                      "published": published_agreement(human, published)}
            if args.model:
                result["local"] = local_agreement(human, endpoint(args), args.limit, args.prompt_version)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        elif args.command == "judge-set":
            from hashlib import sha256
            from .judging import judge_custom

            raw = args.input.read_bytes()
            result = judge_custom(strict_json(raw), endpoint(args), args.prompt_version)
            result["input_sha256"] = sha256(raw).hexdigest()
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        else:
            with database(args.db) as conn:
                record_feedback(conn, args.run_id, args.item_id, args.event_id, args.category)
            result = {"stored": True}
        printed = {key: value for key, value in result.items() if key != "details"}
        if args.command == "judge" and "local" in printed:
            printed["local"] = {key: value for key, value in printed["local"].items() if key != "details"}
        print(json.dumps(printed, indent=2, allow_nan=False))
        return 2 if result.get("route") == "invalid_input" else 0
    except (ValueError, OSError, RecursionError, sqlite3.Error, KeyError) as exc:
        p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
