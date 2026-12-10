# jevotator

Simple, config-based framework for conditional text annotation batteries—supporting the OpenRouter Decisions API (Jev and other Decisions models), OpenAI-compatible Chat APIs, and custom backends.

## Install

```bash
pip install -e .
```

## 1. Define questions (`questions/`)

Plain text files with instructions, `- label: description` choices, optional `{{param}}` slots, and optional YAML frontmatter for defaults:

```text
---
defaults:
  unit: sentence
---
Does `{{unit}}` make an assertion?

- yes: States a factual, evaluative, or general claim.
- no: A question, command, greeting, or fragment.
```

For free-text or structured JSON questions (supported by `chat` and `mock`), set `type: text` or `type: json` (with `fields:` shorthand or full JSON `schema:`, enforced via the Chat API's `json_schema` response format). Downstream questions can reference earlier answers via `{{answers.<alias>}}` or `{{answers.<alias>.<field>}}`.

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

Or mix multiple annotators, probability triggers, and config (see [examples/batteries/hybrid.yaml](examples/batteries/hybrid.yaml)):

```yaml
annotators:
  fast:  { backend: jev, model: typesafe/jev-1.13 }
  judge: { backend: chat, model: openai/gpt-4.1-mini, reasoning: true }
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
```

## 3. Run on CSV or JSON

```bash
jevotator validate examples/batteries/hybrid.yaml -i examples/sample.csv
jevotator quote    examples/batteries/hybrid.yaml -i examples/sample.csv
jevotator run      examples/batteries/hybrid.yaml -i examples/sample.csv -o out.csv --yes
```

Or from Python:

```python
from jevotator import annotate

res = annotate("examples/batteries/simple.yaml", "examples/questions", "examples/sample.csv")
rows = res.to_flat_rows()
```

Built-in backends: `decisions`, `jev`, `chat`, `mock`. Register your own with `register_backend(name, factory)` by subclassing `Backend` (one method: `decide`).
