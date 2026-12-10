"""Tests for multi-annotation audit passes, sampling modes, and inter-annotator agreement reports."""

import json
from pathlib import Path

import pytest

from jevotator import (
    Battery,
    BatteryValidationError,
    MockBackend,
    QuestionIndex,
    Runner,
    parse_question,
)
from jevotator.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def _index() -> QuestionIndex:
    return QuestionIndex(
        {
            "gate": parse_question("Has assertion?\n\n- yes: Yes\n- no: No", "gate"),
            "leaf": parse_question("Leaf?\n\n- a: A\n- b: B", "leaf"),
            "side": parse_question("Side?\n\n- x: X\n- y: Y", "side"),
        }
    )


def _branching_battery(mode: str, sample: str = "1.0", extra_audit: str = "") -> Battery:
    return Battery.from_yaml_str(
        f"""
id: id
state: [text]
annotators:
  fast:  {{ backend: mock, model: fast-1 }}
  judge: {{ backend: mock, model: judge-1, supports_probabilities: false }}
default_annotator: fast
questions:
  - gate:
      yes: leaf
  - side
audit:
  annotator: judge
  sample: {sample}
  seed: 42
  mode: {mode}
{extra_audit}
"""
    )


def _diverging_backends():
    # r1: fast=yes, judge=yes (both ask leaf; fast=a, judge=a -> agree)
    # r2: fast=yes, judge=no  (primary asks leaf=a; judge skips leaf in independent, answers leaf=b in mirror/both)
    # r3: fast=no,  judge=yes (primary skips leaf; judge asks leaf=b in independent/both, skips in mirror)
    # r4: fast=no,  judge=no  (neither asks leaf; side disagrees: fast=x, judge=y)
    fast = MockBackend(
        model="fast-1",
        resolver=lambda st, alias, _rq: (
            "yes" if st["text"] in ("r1", "r2") else "no"
        )
        if alias == "gate"
        else ("a" if alias == "leaf" else "x"),
    )
    judge = MockBackend(
        model="judge-1",
        supports_probabilities=False,
        resolver=lambda st, alias, _rq: (
            "yes" if st["text"] in ("r1", "r3") else "no"
        )
        if alias == "gate"
        else ("a" if (alias == "leaf" and st["text"] == "r1") else "b" if alias == "leaf" else ("x" if st["text"] in ("r1", "r2") else "y")),
    )
    return fast, judge


def test_audit_modes_independent_mirror_and_both():
    rows = [{"id": f"id{i}", "text": f"r{i}"} for i in range(1, 5)]
    idx = _index()

    # 1. independent
    fast, judge = _diverging_backends()
    res_ind = Runner(_branching_battery("independent"), idx, annotators={"fast": fast, "judge": judge}).run(rows)
    assert set(res_ind.items[1].audits["judge"].keys()) == {"gate", "side"}  # r2: judge skipped leaf
    assert set(res_ind.items[2].audits["judge"].keys()) == {"gate", "leaf", "side"}  # r3: judge asked leaf
    rep_ind = res_ind.agreement().by_audit["judge"]
    assert rep_ind.questions["leaf"].n_both_answered == 1
    assert rep_ind.questions["leaf"].n_primary_only == 1
    assert rep_ind.questions["leaf"].n_audit_only == 1

    # 2. mirror_primary
    fast, judge = _diverging_backends()
    res_mir = Runner(_branching_battery("mirror_primary"), idx, annotators={"fast": fast, "judge": judge}).run(rows)
    assert set(res_mir.items[1].audits["judge"].keys()) == {"gate", "leaf", "side"}  # mirrored r2 leaf
    assert set(res_mir.items[2].audits["judge"].keys()) == {"gate", "side"}  # r3: primary skipped leaf
    rep_mir = res_mir.agreement().by_audit["judge"]
    assert rep_mir.questions["leaf"].n_both_answered == 2
    assert rep_mir.questions["leaf"].n_primary_only == 0
    assert rep_mir.questions["leaf"].n_audit_only == 0
    assert rep_mir.questions["leaf"].exact_agreement == pytest.approx(0.5)

    # 3. both (union of independent walk AND primary-asked questions)
    fast, judge = _diverging_backends()
    res_both = Runner(_branching_battery("both"), idx, annotators={"fast": fast, "judge": judge}).run(rows)
    assert set(res_both.items[1].audits["judge"].keys()) == {"gate", "leaf", "side"}  # mirrored r2 leaf
    assert set(res_both.items[2].audits["judge"].keys()) == {"gate", "leaf", "side"}  # independent r3 leaf
    rep_both = res_both.agreement().by_audit["judge"]
    assert rep_both.questions["leaf"].n_both_answered == 2
    assert rep_both.questions["leaf"].n_primary_only == 0
    assert rep_both.questions["leaf"].n_audit_only == 1


def test_deterministic_fraction_and_exact_count_sampling():
    idx = _index()
    rows_20 = [{"id": f"doc_{i}", "text": f"t{i}"} for i in range(20)]
    rows_40 = [{"id": f"doc_{i}", "text": f"t{i}"} for i in range(40)]

    # Fraction sampling is append-stable (first 20 rows keep exact same audit membership!)
    bat_frac = _branching_battery("mirror_primary", sample="0.25")
    r20 = Runner(bat_frac, idx).run(rows_20)
    r40 = Runner(bat_frac, idx).run(rows_40)
    audited_in_20 = {it.row["id"] for it in r20.items if "judge" in it.audits}
    audited_in_40_prefix = {it.row["id"] for it in r40.items[:20] if "judge" in it.audits}
    assert audited_in_20 == audited_in_40_prefix
    assert 0 < len(audited_in_20) < 20

    # Exact integer count sampling audits exactly K rows
    bat_int = _branching_battery("mirror_primary", sample="5")
    r_int = Runner(bat_int, idx).run(rows_20)
    audited_ids = [it.row["id"] for it in r_int.items if "judge" in it.audits]
    assert len(audited_ids) == 5
    # Reproducible with same seed
    r_int2 = Runner(bat_int, idx).run(rows_20)
    assert [it.row["id"] for it in r_int2.items if "judge" in it.audits] == audited_ids


def test_per_node_sampling_and_audit_question_subset():
    idx = _index()
    bat = Battery.from_yaml_str(
        """
id: id
state: [text]
annotators:
  fast:  { backend: mock, model: f1 }
  judge: { backend: mock, model: j1 }
default_annotator: fast
questions:
  - gate:
      yes:
        question: leaf
        sample: 0.5
        seed: 7
  - side
audit:
  - name: judge_side
    annotator: judge
    sample: 4
    seed: 1
    questions: [side]
    mode: mirror_primary
"""
    )
    rows = [{"id": f"r{i}", "text": f"s{i}"} for i in range(12)]
    res = Runner(bat, idx).run(rows)
    leaf_asked = sum("leaf" in it.answers for it in res.items)
    assert 0 < leaf_asked < 12

    audited_rows = [it for it in res.items if "judge_side" in it.audits]
    assert len(audited_rows) == 4
    assert all(set(it.audits["judge_side"].keys()) == {"side"} for it in audited_rows)

    flat = res.to_flat_rows()
    assert "audited__judge_side" in flat[0]
    assert "side__judge_side" in flat[0]
    assert "gate__judge_side" not in flat[0]


def test_agreement_cohens_kappa_confusion_and_cli_report(tmp_path: Path, capsys):
    idx = _index()
    # 10 rows for `side`:
    #   4x (x, x), 3x (y, y), 2x (x, y), 1x (y, x)
    # po = 7/10 = 0.70
    # p_fast(x)=0.6, p_fast(y)=0.4; p_judge(x)=0.5, p_judge(y)=0.5
    # pe = 0.6*0.5 + 0.4*0.5 = 0.50
    # kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    fast_labels = ["x", "x", "x", "x", "y", "y", "y", "x", "x", "y"]
    judge_labels = ["x", "x", "x", "x", "y", "y", "y", "y", "y", "x"]

    fast = MockBackend(
        model="f",
        resolver=lambda st, alias, _rq: fast_labels[int(st["i"])] if alias == "side" else "no",
    )
    judge = MockBackend(
        model="j",
        supports_probabilities=False,
        resolver=lambda st, alias, _rq: judge_labels[int(st["i"])] if alias == "side" else "no",
    )
    bat = Battery.from_yaml_str(
        """
annotators:
  fast:  { backend: mock, model: f }
  judge: { backend: mock, model: j, supports_probabilities: false }
default_annotator: fast
questions:
  - side
audit:
  annotator: judge
  sample: 1.0
  mode: mirror_primary
"""
    )
    rows = [{"i": i} for i in range(10)]
    res = Runner(bat, idx, annotators={"fast": fast, "judge": judge}).run(rows)
    rep = res.agreement().by_audit["judge"].questions["side"]
    assert rep.n_both_answered == 10
    assert rep.exact_agreement == pytest.approx(0.70)
    assert rep.cohens_kappa == pytest.approx(0.40)
    assert rep.disagreements == [("x", "y", 2), ("y", "x", 1)]
    assert rep.confusion == {"x": {"x": 4, "y": 2}, "y": {"x": 1, "y": 3}}
    assert "0.400" in res.agreement().summary()

    # Save nested JSON and verify standalone `jevotator report` CLI command
    out_json = tmp_path / "audited.json"
    out_json.write_text(json.dumps(res.to_nested_records()), encoding="utf-8")
    assert main(["report", str(out_json)]) == 0
    cli_out = capsys.readouterr().out
    assert "Audit 'judge'" in cli_out
    assert "0.400" in cli_out

    assert main(["report", str(out_json), "--json"]) == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["judge"]["questions"]["side"]["cohens_kappa"] == pytest.approx(0.40)


def test_audit_validation_warnings_errors_and_example_cli(tmp_path: Path, capsys):
    idx = _index()
    idx_with_text = QuestionIndex(
        {**dict(idx), "note": parse_question("---\ntype: text\n---\nNote.", "note")}
    )

    # Error: audit backend (jev) doesn't support free-text question included in audit
    bat_bad_type = Battery.from_yaml_str(
        """
annotators:
  writer: { backend: chat, model: openai/gpt-4.1-mini }
  jev_be: { backend: jev }
default_annotator: writer
questions:
  - note
audit:
  annotator: jev_be
  sample: 0.5
"""
    )
    with pytest.raises(BatteryValidationError, match="cannot evaluate question 'note'"):
        Runner(bat_bad_type, idx_with_text).validate([{"text": "hi"}])

    # Warning (non-fatal): chat audit running independent/both over Jev probability trigger
    bat_warn = Battery.from_yaml_str(
        """
annotators:
  fast:  { backend: jev }
  judge: { backend: chat, model: openai/gpt-4.1-mini }
default_annotator: fast
questions:
  - gate:
      yes (>= 0.25): leaf
audit:
  annotator: judge
  sample: 0.5
  mode: both
"""
    )
    warnings = Runner(bat_warn, idx).validate([{"text": "hi"}])
    assert any("fall back to argmax" in w for w in warnings)

    # End-to-end CLI smoke test on examples/batteries/audit.yaml
    audit_yaml = str(EXAMPLES / "batteries" / "audit.yaml")
    sample_csv = str(EXAMPLES / "sample.csv")
    out_json = tmp_path / "audit_out.json"
    rep_json = tmp_path / "audit_report.json"

    assert main(["quote", audit_yaml, "-i", sample_csv, "--no-cache"]) == 0
    q_out = capsys.readouterr().out
    assert "Audit sample:" in q_out

    assert (
        main(
            [
                "run",
                audit_yaml,
                "-i",
                sample_csv,
                "--backend",
                "mock",
                "--no-cache",
                "-o",
                str(out_json),
                "--report",
                str(rep_json),
            ]
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "Audit 'judge'" in err
    assert rep_json.exists()
    assert "judge" in json.loads(rep_json.read_text(encoding="utf-8"))
