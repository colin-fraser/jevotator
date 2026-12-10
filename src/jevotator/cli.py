"""Command-line interface for jevotator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .agreement import compute_agreement
from .backends import get_backend, list_backends
from .battery import Battery
from .cache import AnswerCache
from .errors import JevotatorError
from .io import read_rows, write_results
from .migrate import migrate_questions
from .question import QuestionIndex
from .runner import Runner

DEFAULT_CACHE_FILE = ".jevotator_cache.jsonl"


def _resolve_questions_path(explicit: str | None, battery_path: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    candidates: list[Path] = [Path("questions"), Path("questions.md")]
    if battery_path:
        bdir = Path(battery_path).resolve().parent
        candidates.extend(
            [
                bdir / "questions",
                bdir / "questions.md",
                bdir.parent / "questions",
                bdir.parent / "questions.md",
            ]
        )
    for cand in candidates:
        if cand.exists():
            return cand
    return Path("questions")


def _build_runner(args: argparse.Namespace) -> tuple[Battery, QuestionIndex, Runner]:
    bpath = Path(args.battery)
    qpath = _resolve_questions_path(args.questions, args.battery)
    index = QuestionIndex.from_path(qpath)
    battery = Battery.from_yaml(bpath)

    override_backend = None
    if args.backend is not None or args.model is not None:
        default_spec = battery.default_spec()
        backend_name = args.backend or default_spec.backend
        model = args.model if args.model is not None else (
            default_spec.model if backend_name == default_spec.backend else None
        )
        backend_cfg = dict(default_spec.backend_config) if backend_name == default_spec.backend else {}
        override_backend = get_backend(backend_name, model=model, **backend_cfg)

    cache: AnswerCache | None = None
    if not getattr(args, "no_cache", False):
        cache_path = getattr(args, "cache", DEFAULT_CACHE_FILE)
        if cache_path:
            cache = AnswerCache(cache_path)

    runner = Runner(battery=battery, index=index, backend=override_backend, cache=cache)
    return battery, index, runner


def _cmd_questions(args: argparse.Namespace) -> int:
    qpath = _resolve_questions_path(args.questions)
    index = QuestionIndex.from_path(qpath)
    if not index:
        print(f"No questions found in {qpath}")
        return 0
    for qid in sorted(index):
        q = index[qid]
        params = ", ".join(q.params) if q.params else "-"
        if q.kind == "text":
            print(f"{qid}  type=text  params=[{params}]")
        elif q.kind == "json":
            props = list((q.schema or {}).get("properties", {}).keys())
            fields_str = f"  fields=[{', '.join(props)}]" if props else ""
            print(f"{qid}  type=json{fields_str}  params=[{params}]")
        else:
            choices = ", ".join(q.choices.keys())
            print(f"{qid}  choices=[{choices}]  params=[{params}]")
        if q.description:
            first_line = q.description.splitlines()[0]
            print(f"    > {first_line}")
    return 0


def _cmd_backends(_args: argparse.Namespace) -> int:
    for name in list_backends():
        print(name)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    battery, index, runner = _build_runner(args)
    rows = read_rows(args.input, fmt=args.input_format) if args.input else None
    warnings = runner.validate(rows)
    backends = [be.cache_identity for be in runner.resolved_backends()]
    be_str = f"backend={backends[0]}" if len(backends) == 1 else f"backends=[{', '.join(backends)}]"
    print(
        f"OK: battery {battery.name!r} ({len(battery.unique_aliases())} unique questions, "
        f"{be_str})"
        + (f", validated against {len(rows)} input row(s)" if rows is not None else "")
    )
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    return 0


def _cmd_quote(args: argparse.Namespace) -> int:
    _, _, runner = _build_runner(args)
    rows = read_rows(args.input, fmt=args.input_format)
    q = runner.quote(rows)
    print(q.summary())
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    _, _, runner = _build_runner(args)
    rows = read_rows(args.input, fmt=args.input_format)
    q = runner.quote(rows)

    if q.est_usd_max > 0 and not args.yes:
        print(q.summary(), file=sys.stderr)
        if sys.stdin.isatty():
            reply = input("\nProceed with paid backend calls? [y/N] ").strip().lower()
            if reply not in ("y", "yes"):
                print("Aborted.", file=sys.stderr)
                return 1
        else:
            print(
                "\nRefusing to run paid calls non-interactively without --yes.",
                file=sys.stderr,
            )
            return 2

    def _progress(done: int, total: int) -> None:
        if args.quiet:
            return
        if done == total or done % max(1, total // 20) == 0:
            print(f"[{done}/{total}]", file=sys.stderr)

    res = runner.run(
        rows,
        threads=args.threads,
        max_usd=args.max_usd,
        on_progress=_progress,
    )
    write_results(
        res,
        path=args.output,
        fmt=args.output_format,
        include_probabilities=not args.no_probs,
        flat=True if args.flat else None,
    )
    if args.report:
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(
            json.dumps(res.agreement().to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if not args.quiet:
        print(
            f"Done: {len(res.items)} item(s), {res.total_api_calls} API call(s), "
            f"{res.total_cache_hits} cache hit(s), ${res.total_cost_usd:.4f} USD "
            f"in {res.elapsed_seconds:.2f}s",
            file=sys.stderr,
        )
        if res.battery.audits:
            print("", file=sys.stderr)
            print(res.agreement().summary(), file=sys.stderr)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    records = read_rows(args.results, fmt=args.input_format)
    rep = compute_agreement(records)
    if args.as_json:
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(rep.summary())
    return 0


def _cmd_migrate(args: argparse.Namespace) -> int:
    markdown, count = migrate_questions(
        args.source,
        output=args.output,
        title=args.title,
        bold_choices=not args.plain_choices,
        overwrite=args.overwrite,
        verify=True,
    )
    if args.output is None:
        sys.stdout.write(markdown)
    else:
        print(
            f"Migrated {count} question(s) from {args.source} -> {args.output} "
            f"(verified 100% hash-identical for cache preservation)",
            file=sys.stderr,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jevotator",
        description="Config-based framework for Jev and multi-backend text annotators.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # questions
    p_q = sub.add_parser("questions", help="List indexed questions in a directory or Markdown file.")
    p_q.add_argument("-q", "--questions", default=None, help="Path to questions directory or .md file (default: ./questions)")
    p_q.set_defaults(func=_cmd_questions)

    # backends
    p_b = sub.add_parser("backends", help="List registered annotator backends.")
    p_b.set_defaults(func=_cmd_backends)

    def _add_common(p: argparse.ArgumentParser, require_input: bool) -> None:
        p.add_argument("battery", help="Path to battery YAML file.")
        p.add_argument("-q", "--questions", default=None, help="Path to questions directory or .md file.")
        p.add_argument(
            "-i",
            "--input",
            required=require_input,
            default=None,
            help="Input data file (.csv, .json list of maps, or .jsonl).",
        )
        p.add_argument("--input-format", default=None, choices=["csv", "json", "jsonl"], help="Override input format.")
        p.add_argument("--backend", default=None, help="Override annotator backend (e.g. decisions, jev, chat, mock).")
        p.add_argument("--model", default=None, help="Override backend model.")

    # validate
    p_val = sub.add_parser("validate", help="Validate a battery YAML against questions and optional input.")
    _add_common(p_val, require_input=False)
    p_val.set_defaults(func=_cmd_validate)

    # quote
    p_qt = sub.add_parser("quote", help="Estimate uncached API calls and USD cost (dry run).")
    _add_common(p_qt, require_input=True)
    p_qt.add_argument("--cache", default=DEFAULT_CACHE_FILE, help=f"Cache JSONL path (default: {DEFAULT_CACHE_FILE}).")
    p_qt.add_argument("--no-cache", action="store_true", help="Ignore existing cache when quoting.")
    p_qt.set_defaults(func=_cmd_quote)

    # run
    p_run = sub.add_parser("run", help="Run a battery over input data.")
    _add_common(p_run, require_input=True)
    p_run.add_argument("-o", "--output", default=None, help="Output file (.csv, .json, .jsonl). Defaults to stdout.")
    p_run.add_argument("--output-format", default=None, choices=["csv", "json", "jsonl"], help="Override output format.")
    p_run.add_argument("--cache", default=DEFAULT_CACHE_FILE, help=f"Cache JSONL path (default: {DEFAULT_CACHE_FILE}).")
    p_run.add_argument("--no-cache", action="store_true", help="Disable caching.")
    p_run.add_argument("-j", "--threads", type=int, default=8, help="Concurrent worker threads (default: 8).")
    p_run.add_argument("--max-usd", type=float, default=None, help="Hard USD spend cap.")
    p_run.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt for paid backends.")
    p_run.add_argument("--no-probs", action="store_true", help="Omit p_<q>_<choice> columns from flat output.")
    p_run.add_argument("--flat", action="store_true", help="Emit flat rows even for JSON/JSONL output.")
    p_run.add_argument("--report", default=None, help="Optional JSON path to save the audit agreement report.")
    p_run.add_argument("--quiet", action="store_true", help="Suppress progress/summary output on stderr.")
    p_run.set_defaults(func=_cmd_run)

    # report
    p_rep = sub.add_parser("report", help="Print an inter-annotator agreement report from saved JSON/JSONL output.")
    p_rep.add_argument("results", help="Path to saved nested results (.json or .jsonl).")
    p_rep.add_argument("--input-format", default=None, choices=["json", "jsonl"], help="Override input format.")
    p_rep.add_argument("--json", dest="as_json", action="store_true", help="Output agreement report as JSON.")
    p_rep.set_defaults(func=_cmd_report)

    # migrate
    p_mig = sub.add_parser(
        "migrate",
        help="Migrate single-question files (e.g. questions/) into one Markdown bank with verified cache hashes.",
    )
    p_mig.add_argument("source", help="Source questions directory (or file).")
    p_mig.add_argument("-o", "--output", default=None, help="Output .md file path (defaults to stdout).")
    p_mig.add_argument("--title", default=None, help="Optional '# Title' heading at top of the Markdown file.")
    p_mig.add_argument("--plain-choices", action="store_true", help="Emit '- label:' instead of '- **label**:'.")
    p_mig.add_argument("--overwrite", action="store_true", help="Overwrite output file if it already exists.")
    p_mig.set_defaults(func=_cmd_migrate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (JevotatorError, FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
