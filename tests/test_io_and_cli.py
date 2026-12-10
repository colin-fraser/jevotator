"""Tests for CSV/JSON/JSONL I/O, high-level annotate(), and the CLI against examples/."""

import csv
import json
from pathlib import Path

from jevotator import annotate, read_rows
from jevotator.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def test_examples_csv_and_json_end_to_end(tmp_path: Path):
    csv_res = annotate(
        battery=EXAMPLES / "batteries" / "scope.yaml",
        questions=EXAMPLES / "questions",
        data=EXAMPLES / "sample.csv",
        backend="mock",
        cache=tmp_path / "cache.jsonl",
    )
    json_res = annotate(
        battery=EXAMPLES / "batteries" / "scope.yaml",
        questions=EXAMPLES / "questions",
        data=EXAMPLES / "sample.json",
        backend="mock",
        cache=tmp_path / "cache.jsonl",
    )
    assert len(csv_res.items) == 4
    # Second run over identical JSON data hits cache 100%!
    assert json_res.total_api_calls == 0
    assert json_res.total_cache_hits > 0


def test_cli_commands_against_examples(tmp_path: Path, capsys):
    assert main(["questions", "-q", str(EXAMPLES / "questions")]) == 0
    out = capsys.readouterr().out
    assert "has_assertion" in out
    assert "reframe" in out

    assert main(["backends"]) == 0
    assert "jev" in capsys.readouterr().out

    # Validate both simple and full batteries
    assert (
        main(
            [
                "validate",
                str(EXAMPLES / "batteries" / "simple.yaml"),
                "-q",
                str(EXAMPLES / "questions"),
                "-i",
                str(EXAMPLES / "sample.csv"),
            ]
        )
        == 0
    )
    assert "OK:" in capsys.readouterr().out

    # Quote (dry run)
    assert (
        main(
            [
                "quote",
                str(EXAMPLES / "batteries" / "scope.yaml"),
                "-q",
                str(EXAMPLES / "questions"),
                "-i",
                str(EXAMPLES / "sample.csv"),
                "--no-cache",
            ]
        )
        == 0
    )
    quote_out = capsys.readouterr().out
    assert "Estimated USD:" in quote_out

    # Run with mock backend -> CSV output
    out_csv = tmp_path / "out.csv"
    assert (
        main(
            [
                "run",
                str(EXAMPLES / "batteries" / "scope.yaml"),
                "-q",
                str(EXAMPLES / "questions"),
                "-i",
                str(EXAMPLES / "sample.csv"),
                "--backend",
                "mock",
                "--cache",
                str(tmp_path / "cli_cache.jsonl"),
                "-o",
                str(out_csv),
                "--quiet",
            ]
        )
        == 0
    )
    with out_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert "has_assertion" in rows[0]
    assert "p_has_assertion_yes" in rows[0]
    assert "reframe" in rows[0]

    # Run with JSON input -> JSON output
    out_json = tmp_path / "out.json"
    assert (
        main(
            [
                "run",
                str(EXAMPLES / "batteries" / "scope.yaml"),
                "-q",
                str(EXAMPLES / "questions"),
                "-i",
                str(EXAMPLES / "sample.json"),
                "--backend",
                "mock",
                "--cache",
                str(tmp_path / "cli_cache.jsonl"),
                "-o",
                str(out_json),
                "--quiet",
            ]
        )
        == 0
    )
    records = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(records) == 4
    assert "answers" in records[0]
    assert "has_assertion" in records[0]["answers"]
    assert read_rows(out_csv)[0]["id"] == "s1"
