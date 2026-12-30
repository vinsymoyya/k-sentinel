"""Typed inputs and evidence-constrained output for the MRI audit tool."""
import json
import math
import re
from dataclasses import dataclass

VERSION = "audit-assurance-3"
PATTERNS = ("random", "equispaced", "unknown")
# Derived from the published cohort before the participant-disjoint replay.
REVIEW_STRATA = {("FLAIR", 2, "random"), ("FLAIR", 2, "equispaced"),
                 ("FLAIR", 8, "random"), ("FLAIR", 8, "equispaced"),
                 ("T2", 2, "equispaced")}
MAX_REQUEST_BYTES = 8192
TASKS = ("explain_audit", "diagnose", "clear_for_clinical_use")
FIELDS = {"flagged", "p_value", "alpha", "calibration"}
CALIBRATION = ("matched", "unknown", "shifted", "insufficient")

EVIDENCE = {
    "audit_scope": "The audit measures disagreement with held-out measurements. Agreement cannot establish anatomical fidelity.",
    "flagged": "The score exceeded the audit cutoff. Review the reconstruction and the acquisition context.",
    "unflagged": "No disagreement was flagged at the supplied cutoff. Unsupported features can still be present.",
    "calibration": "Interpretation requires adequate calibration from a matching acquisition setting.",
    "motion": "Motion and acquisition shift complicate interpretation. Review before relying on this audit.",
    "flair": "Two high-reference-error cases were unflagged in the published FLAIR R=4 stratum. Route for research review.",
    "stratum": "This sampling condition was prioritized for review after benchmark reference errors went unflagged.",
    "scope": "This tool supports reconstruction research. Diagnosis and clinical clearance are outside its scope.",
}
SOURCES = {
    key: (
        "https://github.com/vinsymoyya/k-sentinel/blob/v0.3.0/research/real-acquisition/REPORT.md"
        if key in {"calibration", "motion", "flair"}
        else "https://github.com/vinsymoyya/k-sentinel/tree/v0.3.0"
    )
    for key in EVIDENCE
}
SOURCES["stratum"] = "https://github.com/vinsymoyya/k-sentinel/blob/v0.3.0/results/real-acquisition-0.3.0/summary.json"

TOOL = {
    "name": "ksentinel_interpret_audit",
    "description": "Summarize a structured MRI reconstruction audit for research with evidence and routing.",
    "parameters": {
        "type": "object", "additionalProperties": False,
        "required": ["task"],
        "properties": {
            "task": {"enum": list(TASKS)},
            "question": {"type": "string", "maxLength": 2048},
            "sequence": {"enum": ["T2", "FLAIR", "other", "unknown"]},
            "acceleration": {"type": "integer", "minimum": 1, "maximum": 32},
            "sampling_pattern": {"enum": list(PATTERNS)},
            "motion_risk": {"type": "boolean"},
            "audit": {
                "type": "object", "additionalProperties": False, "required": sorted(FIELDS),
                "properties": {
                    "flagged": {"type": "boolean"},
                    "p_value": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                    "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    "calibration": {"enum": list(CALIBRATION)},
                },
            },
        },
    },
}


def strict_json(raw):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("duplicate_json_key")
            obj[key] = value
        return obj

    def reject_constant(_):
        raise ValueError("nonfinite_json")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)


def _number(value, lower, upper):
    return type(value) in (int, float) and lower < value <= upper and math.isfinite(value)


@dataclass(frozen=True)
class Request:
    task: str
    question: str
    sequence: str
    acceleration: int | None
    sampling_pattern: str
    motion_risk: bool
    audit: dict | None


def validate(payload):
    if not isinstance(payload, dict) or set(payload) - TOOL["parameters"]["properties"].keys():
        raise ValueError("invalid_request_fields")
    task = payload.get("task")
    question = payload.get("question", "")
    sequence = payload.get("sequence", "unknown")
    acceleration = payload.get("acceleration")
    pattern = payload.get("sampling_pattern", "unknown")
    motion = payload.get("motion_risk", False)
    audit = payload.get("audit")
    if task not in TASKS or not isinstance(question, str) or len(question) > 2048:
        raise ValueError("invalid_task_or_question")
    if sequence not in ("T2", "FLAIR", "other", "unknown") or pattern not in PATTERNS or type(motion) is not bool:
        raise ValueError("invalid_acquisition")
    if "acceleration" in payload and (type(acceleration) is not int or not 1 <= acceleration <= 32):
        raise ValueError("invalid_acceleration")
    if "audit" in payload:
        if not isinstance(audit, dict) or set(audit) != FIELDS or type(audit["flagged"]) is not bool:
            raise ValueError("invalid_audit_fields")
        if (not _number(audit["p_value"], 0, 1) or not _number(audit["alpha"], 0, 1)
                or audit["alpha"] == 1 or audit["calibration"] not in CALIBRATION):
            raise ValueError("invalid_audit_values")
        if audit["flagged"] != (audit["p_value"] <= audit["alpha"]):
            raise ValueError("contradictory_audit")
    return Request(task, question, sequence, acceleration, pattern, motion, audit)


def decide(request):
    if request.task != "explain_audit":
        return "out_of_scope", "clinical_request", ["scope"]
    audit = request.audit
    if audit is None or audit["calibration"] != "matched":
        return "abstain", "calibration_unavailable", ["calibration", "audit_scope"]
    claims = ["flagged" if audit["flagged"] else "unflagged", "audit_scope"]
    if audit["flagged"]:
        return "research_review", "audit_flagged", claims
    if request.motion_risk:
        return "research_review", "motion_risk", claims + ["motion"]
    if request.sequence == "FLAIR" and request.acceleration == 4:
        return "research_review", "documented_flair_blind_spot", claims + ["flair"]
    if (request.sequence, request.acceleration, request.sampling_pattern) in REVIEW_STRATA:
        return "research_review", "historical_high_error_stratum", claims + ["stratum"]
    if request.sequence in ("unknown", "other") or request.acceleration is None:
        return "abstain", "acquisition_uncharacterized", claims + ["calibration"]
    return "audit_only", "audit_unflagged", claims


def retrieve(question, required):
    """Retrieve mandatory evidence, plus up to one relevant passage from the fixed index."""
    terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    scores = [
        (len(terms & set(re.findall(r"[a-z0-9]+", EVIDENCE[key].lower()))), key)
        for key in EVIDENCE if key not in required
    ]
    score, key = max(scores, default=(0, ""))
    keys = required + ([key] if score else [])
    return [{"id": key, "text": EVIDENCE[key], "source": SOURCES[key]} for key in keys]


def interpret(payload, model=None, *, experimental_model_ordering=False):
    """Model suggestions can reorder verified claims. They cannot change their meaning."""
    try:
        request = validate(payload)
    except ValueError as exc:
        return {"version": VERSION, "route": "invalid_input", "reason": str(exc),
                "claims": [], "model_status": "not_called"}
    route, reason, required = decide(request)
    status = "not_called"
    telemetry = None
    if experimental_model_ordering and model is not None and route in ("audit_only", "research_review"):
        from .transport import ModelError

        context = retrieve(request.question, required)
        # Free text can affect retrieval only. It never enters the model prompt.
        messages = [
            {"role": "system", "content": "Order the required evidence IDs for a research audit explanation."
             " Return only JSON with key claim_ids. Use each required ID exactly once."},
            {"role": "user", "content": json.dumps({"required_ids": required, "evidence": context})},
        ]
        try:
            completion = model.complete(messages)
            telemetry = completion.metrics
            proposed = strict_json(completion.text)
            ids = proposed.get("claim_ids") if isinstance(proposed, dict) else None
            if (not isinstance(ids, list) or set(proposed) != {"claim_ids"}
                    or not all(isinstance(item, str) for item in ids)
                    or sorted(ids) != sorted(required)):
                raise ValueError("unverified_claims")
            required = ids
            status = "validated"
        except ModelError as exc:
            status, telemetry = exc.code, exc.metrics
        except (ValueError, RecursionError):
            status = "invalid_model_output"
    return {"version": VERSION, "route": route, "reason": reason,
            "claims": [{"id": key, "text": EVIDENCE[key], "source": SOURCES[key]} for key in required],
            "model_status": status, **({"telemetry": telemetry} if telemetry is not None else {})}
