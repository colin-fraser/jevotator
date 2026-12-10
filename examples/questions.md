---
defaults:
  unit: sentence
state: [preceding_text, sentence]
---
# Scope & Reframe Question Bank

This single Markdown file defines all the example questions in one readable document.
Any text before the first `##` heading is documentation and ignored by the parser.

## has_assertion

> Gate question to filter out questions, commands, and fragments before running
> the downstream scope rubric. Not sent to the annotator.

Does `{{unit}}` make an assertion (a factual, evaluative, or general claim)?
Read `{{unit}}` as the continuation of `preceding_text`.

- **yes**: The {{unit}} states something that can be true, false, or held as a view:
  e.g. "I trusted my father", "Trust is essential".
- **no**: The {{unit}} makes no assertion (a question, command, greeting, heading,
  or fragment with no claim).

## subject

> Distinguishes grounded particular statements from sweeping abstractions.

What is the broadest assertion made in `{{unit}}` said of: what is its predicate about?
Read `{{unit}}` as the continuation of `preceding_text`.

- **particular**: Particular, identifiable people, things, places, times or events:
  e.g. "I trusted my father", "The bridge on Mill Street closed in May".
- **kind**: A kind or class of people, animals or things in general:
  e.g. "Children tend to trust their parents", "Cats sleep most of the day".
- **abstraction**: An abstract idea, quality or condition as such:
  e.g. "Trust is important to most children", "Connection is the foundation of resilience".

## claim

What kind of claim is the broadest assertion made in `{{unit}}`?
Read `{{unit}}` as the continuation of `preceding_text`.

- **episodic**: What happened or how things were on a particular occasion or period.
- **stative**: A lasting property of particular, identifiable individuals.
- **habitual**: What particular individuals regularly do or did.
- **generic**: What holds in general, of kinds or ideas, not of any particular occasion.

## contestability

What kind of general claim is the broadest assertion made in `{{unit}}`: could a
reasonable reader reject it?
Read `{{unit}}` as the continuation of `preceding_text`.

- **platitude**: A familiar, widely held sentiment almost any reader would accept.
- **contestable**: A position, thesis, or provocation a reasonable reader could argue with.

## reframe

Does `{{unit}}` say what something is or means by replacing another reading of
its nature or meaning?
Read `{{unit}}` as the continuation of `preceding_text`.

- **escalating**: Belittles one reading as ordinary, then replaces it with something grander.
- **lateral**: Replaces one reading with another of similar scale.
- **descending**: Deflates a grand reading into something smaller or plainer.
- **none**: Does not replace one reading of a thing's nature or meaning with another.

## explain_reframe [text]

In one concise sentence, explain what ordinary reading is being downplayed and
what grander reading replaces it in `{{unit}}`.

## extract_reframe [json]

```yaml
fields:
  ordinary_reading: { type: string, description: "The ordinary reading being downplayed" }
  grander_reading:  { type: string, description: "The grander reading replacing it" }
  phrases:          [string]
```

Extract the ordinary reading being downplayed, the grander replacement, and any
key phrases from `{{unit}}`.
