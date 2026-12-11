# jevotator

Simple, config-based framework for conditional text annotation batteries—supporting the OpenRouter Decisions API (Jev and other Decisions models), OpenAI-compatible Chat APIs, and custom backends.

## Install

```bash
pip install -e .
```

## 1. Define questions (`questions.md` or `questions/`)

Put many questions in a single readable Markdown file (`## <id>` sections—see [examples/questions.md](examples/questions.md)) or one question per file in a `questions/` directory. Supports `{{param}}` slots, optional YAML frontmatter for shared defaults, and choice labels with optional `**bold**` or `` `code` `` styling:

````markdown
---
defaults:
  unit: sentence
---
## has_assertion

> Optional human-only note explaining context (not sent to the annotator).

Does `{{unit}}` make an assertion?

- **yes**: States a factual, evaluative, or general claim.
- **no**: A question, command, greeting, or fragment.

## explain_reframe [text]

In one sentence, explain the rhetorical move in `{{unit}}`.

## extract_reframe [json]

```yaml
fields:
  ordinary_reading: { type: string, description: "Ordinary reading being downplayed" }
  grander_reading:  { type: string, description: "Grander reading replacing it" }
  phrases:          [string]
```

Extract the ordinary reading, grander replacement, and key phrases from `{{unit}}`.
````

`[text]` and `[json]` questions work with `chat` and `mock` (`[json]` also accepts a full JSON `schema:` and enforces it via the Chat API's `json_schema` response format). Downstream questions can reference earlier answers via `{{answers.<alias>}}` or `{{answers.<alias>.<field>}}`.

## 2. Compose a battery (`battery.yaml`)

Minimal bare list (sibling questions batch in one call; branches fire conditionally):

```yaml
- has_assertion:
    yes:
      - subject
      - claim:
          generic: contestability
- reframe
```

Or mix multiple annotators, probability triggers, concurrency limits, and QC audits (see [examples/batteries/hybrid.yaml](examples/batteries/hybrid.yaml) and [examples/batteries/audit.yaml](examples/batteries/audit.yaml)):

```yaml
annotators:
  fast:  { backend: jev, model: typesafe/jev-1.13, max_concurrency: 16 }
  judge: { backend: chat, model: openai/gpt-4.1-mini, reasoning: true, max_concurrency: 4 }
default_annotator: fast
id: id
state: [preceding_text, sentence]

questions:
  - has_assertion:
      yes:
        - subject
        - claim:
            generic (>= 0.25):
              question: contestability
              annotator: judge
  - reframe
  - question: extract_reframe
    annotator: judge
    case:                      # branch on JSON fields (mapping = field switches; list = ordered when/then/else)
      phrases:
        nonempty: explain_reframe

audit:                       # optional QC pass on a reproducible subset (prints agreement report)
  annotator: judge
  sample: 0.10               # fraction (0..1] or exact int count; mode: independent | mirror_primary | both
  seed: 42
```

## 3. Run on CSV or JSON

```bash
jevotator validate examples/batteries/audit.yaml -i examples/sample.csv
jevotator quote    examples/batteries/audit.yaml -i examples/sample.csv
jevotator run      examples/batteries/audit.yaml -i examples/sample.csv -j 16 -o out.csv --yes
jevotator report   out.json   # standalone agreement report from saved JSON/JSONL output
```

Or from Python:

```python
from jevotator import annotate

res = annotate("examples/batteries/audit.yaml", "examples/questions", "examples/sample.csv", threads=16)
rows = res.to_flat_rows()
print(res.agreement().summary())
```

Built-in backends: `decisions`, `jev`, `chat`, `mock`. Register your own with `register_backend(name, factory)` by subclassing `Backend` (one method: `decide`). See [NEWS.md](NEWS.md) for recent updates.
