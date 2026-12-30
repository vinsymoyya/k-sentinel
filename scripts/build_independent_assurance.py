"""Freeze new participant IDs, fetch their original M4Raw files, and score the replay."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
import time

from ksentinel.real_acquisition import file_sha256, load_acquisition, rank_pvalue

from run_real_acquisition import condition_key, evaluate

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "research" / "real-acquisition" / "manifest.json"
REV = "46cb84455c0d6653b3b4afe27d56b10fbd4cd424"
SOURCE = f"https://huggingface.co/datasets/mylyu/M4Raw_brain/resolve/{REV}"
ORIGINAL_RESULTS = ROOT / "results" / "real-acquisition-0.3.0"
FILES = {("T2", "1"), ("T2", "2"), ("FLAIR", "1")}
N = 20
SELECTION_SEED = "ksentinel-audit-assurance-independent-v1"
FROZEN = ROOT / "results" / "main" / "cnn_seed11.pt"
TUNED = ORIGINAL_RESULTS / "m4raw_finetuned_seed20261105.pt"
FROZEN_CALIBRATION = ORIGINAL_RESULTS / "summary.json"


def read_json(path):
    return json.loads(path.read_bytes())


def source_inputs(metadata):
    filenames = {"metadata__acquisitions.tsv": "acquisitions.tsv",
                 "metadata__file_inventory.tsv": "file_inventory.tsv"}
    metadata.mkdir(parents=True, exist_ok=True)
    for name, upstream in filenames.items():
        path = metadata / name
        if not path.is_file():
            import requests

            response = requests.get(f"{SOURCE}/metadata/{upstream}", timeout=(12, 45))
            response.raise_for_status()
            path.write_bytes(response.content)
    return tuple(metadata / name for name in filenames)


def select(acquisitions, inventory):
    metadata = list(csv.DictReader(acquisitions.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    hashes = {row["relative_path"]: row["sha256"] for row in csv.DictReader(
        inventory.read_text(encoding="utf-8").splitlines(), delimiter="\t")}
    prior = {row["scan_id"] for row in read_json(ORIGINAL)["files"]}
    people = {}
    for row in metadata:
        slot = row["sequence"], row["repetition"]
        if row["participant_split"] == "train" and row["scan_id"] not in prior and slot in FILES:
            people.setdefault(row["scan_id"], {})[slot] = row
    complete = [p for p, rows in people.items() if rows.keys() == FILES]
    selected = sorted(complete, key=lambda p: sha256(f"{SELECTION_SEED}:{p}".encode()).digest())[:N]
    if len(selected) != N:
        raise ValueError("insufficient disjoint participants")
    return {"source": SOURCE, "license": "CC-BY-4.0", "selection_seed": SELECTION_SEED,
            "source_partition": "train", "participants": N,
            "original_manifest_sha256": file_sha256(ORIGINAL),
            "frozen_calibration_sha256": file_sha256(FROZEN_CALIBRATION),
            "frozen_checkpoint_sha256": file_sha256(FROZEN),
            "finetuned_checkpoint_sha256": file_sha256(TUNED),
            "source_metadata_sha256": {p.name: file_sha256(p) for p in (acquisitions, inventory)},
            "files": [dict(people[p][slot], role="test",
                           sha256=hashes[people[p][slot]["relative_path"]])
                      for p in selected for slot in sorted(FILES)]}


def fetch(item, data):
    import requests

    relative = item["relative_path"]
    if not re.fullmatch(r"multicoil_train/[0-9]+_(?:FLAIR01|T201|T202)\.h5", relative):
        raise ValueError("unexpected public acquisition path")
    root = data.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("public acquisition path escapes cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and file_sha256(path) == item["sha256"]:
        return
    pending = path.with_suffix(".partial")
    for attempt in range(3):
        try:
            with requests.get(f"{SOURCE}/{relative}", stream=True, timeout=(12, 45)) as response:
                response.raise_for_status()
                with pending.open("wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if pending.stat().st_size != int(item["bytes"]) or file_sha256(pending) != item["sha256"]:
                raise ValueError("file hash or byte count mismatch")
            pending.replace(path)
            return
        except (OSError, ValueError, requests.RequestException) as exc:
            if attempt == 2:
                raise RuntimeError(f"failed download: {item['relative_path']}") from exc
            time.sleep(attempt + 1)


def score(manifest, data, output):
    import torch
    from ksentinel.model_io import load_model

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original_ids = {row["scan_id"] for row in read_json(ORIGINAL)["files"]}
    items = manifest["files"]
    ids = {row["scan_id"] for row in items}
    if (manifest["source"] != SOURCE or manifest["original_manifest_sha256"] != file_sha256(ORIGINAL)
            or len(ids) != N or len(items) != N * len(FILES) or original_ids & ids
            or len({row["relative_path"] for row in items}) != len(items)
            or any({(row["sequence"], row["repetition"]) for row in items if row["scan_id"] == person} != FILES
                   for person in ids)):
        raise ValueError("independent replay participant or file separation failed")
    if manifest["frozen_calibration_sha256"] != file_sha256(FROZEN_CALIBRATION):
        raise ValueError("frozen calibration digest mismatch")
    release = read_json(FROZEN_CALIBRATION)
    calibration = {tuple(item["condition"]): item for item in release["calibrations"]}
    models = {
        "zero_fill": None,
        "phantom_cnn": load_model(FROZEN, manifest["frozen_checkpoint_sha256"]).to(memory_format=torch.channels_last),
        "m4raw_finetuned_cnn": load_model(TUNED, manifest["finetuned_checkpoint_sha256"]).to(
            memory_format=torch.channels_last),
    }
    staging = output.with_suffix(".tmp")
    keep = ("scan_id", "role", "sequence", "repetition", "pattern", "acceleration", "method",
            "audit_score", "rss_nrmse", "fused_rss_nrmse", "acquired_relative_residual")
    with staging.open("w", encoding="utf-8", newline="\n") as stream:
        for i, item in enumerate(items, 1):
            deadline = time.monotonic() + 360
            while not (data / item["relative_path"]).is_file() and time.monotonic() < deadline:
                time.sleep(2)
            kspace, reference, support, rss_check = load_acquisition(data, item)
            for row in evaluate(item, kspace, reference, support, models, rss_check):
                ref = calibration[condition_key(row)]
                p = rank_pvalue(row["audit_score"], ref["scores"])
                # Round stored observables only after computing frozen labels.
                record = {key: round(row[key], 10) if type(row[key]) is float else row[key] for key in keep}
                record.update(p_value=p, flagged=p <= .05,
                              high_reference_error=row["rss_nrmse"] > ref["high_reference_error_cutoff"])
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
            if i % 10 == 0:
                stream.flush()
                print(f"Evaluated {i}/{len(items)} acquisitions", flush=True)
    staging.replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("select", "fetch", "score"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.command == "select":
        if args.metadata is None:
            p.error("select requires --metadata")
        manifest = select(*source_inputs(args.metadata))
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    elif args.command == "fetch":
        if args.data is None:
            p.error("fetch requires --data")
        items = read_json(args.manifest)["files"]
        with ThreadPoolExecutor(max_workers=8) as executor:
            for i, _ in enumerate(executor.map(lambda item: fetch(item, args.data), items), 1):
                if i % 10 == 0:
                    print(f"Verified {i}/{len(items)} downloads", flush=True)
    else:
        if args.data is None or args.output is None:
            p.error("score requires --data and --output")
        score(read_json(args.manifest), args.data, args.output)


if __name__ == "__main__":
    main()
