"""CSV, JSON, and JSONL input/output helpers."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from .runner import RunResult


def _infer_format(path: Path, fmt: str | None) -> str:
    if fmt is not None:
        norm = fmt.strip().lower().lstrip(".")
        if norm in ("csv", "json", "jsonl", "ndjson"):
            return "jsonl" if norm == "ndjson" else norm
        raise ValueError(f"Unsupported format {fmt!r}; expected 'csv', 'json', or 'jsonl'")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    raise ValueError(
        f"Cannot infer format from extension {suffix!r} ({path}); pass fmt='csv'|'json'|'jsonl'."
    )


def read_rows(path: str | Path, fmt: str | None = None) -> list[dict[str, Any]]:
    """Read input records from a CSV file, JSON list of maps, or JSONL file."""
    p = Path(path)
    kind = _infer_format(p, fmt)

    if kind == "csv":
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return []
            return [dict(row) for row in reader]

    if kind == "json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"JSON input {p} must be a list of objects (maps), got {type(data).__name__}")
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"JSON input {p}[{i}] must be an object (map), got {type(item).__name__}")
        return data

    # jsonl
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"JSONL input {p}:{lineno} must be a JSON object, got {type(item).__name__}")
            rows.append(item)
    return rows


def write_results(
    result: RunResult,
    path: str | Path | None = None,
    fmt: str | None = None,
    include_probabilities: bool = True,
    flat: bool | None = None,
) -> None:
    """Write RunResult to CSV, JSON, or JSONL (or stdout when path is None)."""
    if path is None:
        kind = (fmt or "json").strip().lower().lstrip(".")
        if kind == "ndjson":
            kind = "jsonl"
        _write_stream(result, sys.stdout, kind, include_probabilities=include_probabilities, flat=flat)
        return

    p = Path(path)
    kind = _infer_format(p, fmt)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        _write_stream(result, fh, kind, include_probabilities=include_probabilities, flat=flat)


def _write_stream(
    result: RunResult,
    stream: TextIO,
    kind: str,
    include_probabilities: bool,
    flat: bool | None,
) -> None:
    if kind == "csv":
        flat_rows = result.to_flat_rows(include_probabilities=include_probabilities)
        if not flat_rows:
            return
        fieldnames: list[str] = []
        seen: set[str] = set()
        for row in flat_rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in flat_rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        return

    use_flat = bool(flat) if flat is not None else False
    records = (
        result.to_flat_rows(include_probabilities=include_probabilities)
        if use_flat
        else result.to_nested_records()
    )

    if kind == "json":
        json.dump(records, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        return

    if kind == "jsonl":
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return

    raise ValueError(f"Unsupported output format {kind!r}")
