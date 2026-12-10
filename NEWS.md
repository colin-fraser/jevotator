# NEWS

## 2026-12-10 — Multi-annotation audits & agreement reports
- Added top-level `audit:` blocks (single spec or list of specs) to re-run all or selected questions on a stronger/second annotator over a reproducible sample (`sample:` as a float fraction using append-stable hash sampling, or an exact integer row count).
- Supported three branch-alignment modes: `independent` (audit walks the tree on its own answers), `mirror_primary` (audit answers the exact questions the primary run asked), and `both` (union of both, reusing cached answers).
- Added optional per-node `sample:` and `seed:` for sampling individual branches inside a battery.
- Added pure-Python inter-annotator agreement reporting (`result.agreement()`, automatic summary after `jevotator run`, `--report <path.json>`, and standalone `jevotator report <results.json|jsonl> [--json]`) with exact agreement %, Cohen's κ, branch divergence counts, top disagreement pairs, and confusion matrices.
- Extended `quote()`, flat CSV outputs (`audited__<name>`, `<alias>__<name>`), and nested JSON/JSONL outputs (`audits:`) for audit passes.
- Added [examples/batteries/audit.yaml](examples/batteries/audit.yaml).

## 2026-12-10 (`c1a30ac`)

### Parallel processing & per-annotator limits
- Added within-wave parallel dispatch across distinct backends (on a dedicated wave pool) alongside row-level `-j / --threads` parallelism.
- Added per-annotator `max_concurrency` semaphores and `rate_limit` (requests/sec) controls (without affecting cache keys).
- Added fail-fast `stop_event` cancellation on `BudgetExceededError` / errors and automatic HTTP connection pool scaling.

### Free-text & structured JSON question types
- Added `type: text` questions (verbatim prompt body, supported by `chat` and `mock`).
- Added `type: json` questions with concise `fields:` shorthand or full JSON Schema `schema:`, natively enforced via the Chat API's strict `json_schema` response format (with automatic `json_object` fallback for unconstrained JSON and client-side schema validation).
- Added unconditional `"*"` chaining and ancestor answer interpolation via `{{answers.<alias>}}` and `{{answers.<alias>.<field>}}`.
- Added [examples/questions/explain_reframe.txt](examples/questions/explain_reframe.txt) and [examples/questions/extract_reframe.txt](examples/questions/extract_reframe.txt).

## 2026-12-10 (`6f1daa1`)

### Initial release
- Question DSL (`questions/*.txt|.q|.md`) with `{{param}}` templates, optional YAML frontmatter, and content-hash IDs.
- Conditional battery YAML supporting bare-list syntax, argmax / union / negated / probability-threshold triggers, wave batching, static validation, dry-run cost quoting, and `--max-usd` guardrails.
- Pluggable backend architecture with built-in `decisions` (generic OpenRouter Decisions API), `jev` (`typesafe/jev-1.13` preset), `chat` (OpenAI-compatible Chat Completions with structured JSON outputs and optional `reasoning`), and `mock` backends, plus multi-annotator per-question routing (`annotators:` presets and inline overrides).
- Thread-safe per-question content-addressed JSONL cache, CSV / JSON / JSONL I/O, Python API (`annotate`, `Runner`), and `jevotator` CLI.
