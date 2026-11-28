#!/usr/bin/env python3
"""Find the exact archived worker program recorded by a frozen protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    expected = protocol["code_sha256"]
    required = set(expected)
    if "run_representation_residual.py" not in required:
        raise ValueError("Frozen protocol does not identify the worker program")
    seen, candidates = set(), []
    for root in args.root:
        root = root.resolve()
        if not root.is_dir():
            continue
        for program in root.rglob("run_representation_residual.py"):
            program = program.resolve()
            if program in seen:
                continue
            seen.add(program)
            folder = program.parent
            files, missing, mismatched = {}, [], []
            for name, checksum in expected.items():
                path = folder / name
                if not path.is_file():
                    missing.append(name)
                    continue
                actual = sha(path)
                files[name] = {"path": str(path), "sha256": actual}
                if actual != checksum:
                    mismatched.append(name)
            candidates.append({
                "program": str(program), "files": files,
                "missing": missing, "mismatched": mismatched,
                "exact_match": not missing and not mismatched,
            })
    matches = [row for row in candidates if row["exact_match"]]
    if not matches:
        summary = {
            "status": "BLOCKED_NO_EXACT_FROZEN_PROGRAM",
            "protocol": str(args.protocol.resolve()),
            "expected_code_sha256": expected,
            "candidates": candidates,
        }
    else:
        # Duplicate archived copies are acceptable only because every required
        # program/config file has already matched the same frozen hashes.
        summary = {
            "status": "PASS", "protocol": str(args.protocol.resolve()),
            "expected_code_sha256": expected,
            "selected_program": matches[0]["program"],
            "exact_matches": matches,
            "candidates_checked": len(candidates),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output.exists():
        if args.output.read_text(encoding="utf-8") != content:
            raise ValueError(f"Frozen worker resolution changed: {args.output}")
    else:
        args.output.write_text(content, encoding="utf-8")
    if summary["status"] != "PASS":
        raise ValueError(f"No exact frozen worker program; inspect {args.output}")
    print("FROZEN_WORKER_PROGRAM_PASS", summary["selected_program"])


if __name__ == "__main__":
    main()
