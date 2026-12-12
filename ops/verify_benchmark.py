"""Verify captured bytes and reconcile delivered tokens against each load cell."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def verify(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    files = {"summary.csv", "requests.jsonl", "memory.jsonl"}
    if set(manifest["artifacts"]) != files:
        raise ValueError("unexpected artifact set")
    for name in files:
        with (path / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != manifest["artifacts"][name]:
                raise ValueError(f"checksum mismatch for {name}")

    def key(row):
        return row["profile"], int(row["prompt_tokens"]), int(row["concurrency"])

    groups = defaultdict(list)
    for line in (path / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        groups[key(row)].append(row)
    with (path / "summary.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            records = groups.pop(key(row))
            ok = [r for r in records if r["status"] == "ok"]
            generated = sum(sum(r["chunk_tokens"]) for r in ok)
            counts = [
                len(records),
                len(ok),
                len(records) - len(ok),
                generated,
                sum(len(r["itl_s"]) for r in ok),
            ]
            if counts != [
                int(row[c])
                for c in ("requests", "successful", "errors", "output_tokens", "itl_observations")
            ]:
                raise ValueError(f"count mismatch for {key(row)}")
            if sorted(r["index"] for r in records) != list(range(len(records))):
                raise ValueError("missing or duplicate request index")
            if not math.isclose(generated / float(row["elapsed_s"]), float(row["output_tokens_s"])):
                raise ValueError("throughput mismatch")
    if groups:
        raise ValueError("unexpected workload cells")
    print(f"Verified checksums, load cells and delivered-token accounting in {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    verify(p.parse_args().path)
