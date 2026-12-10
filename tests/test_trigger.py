"""Tests for branch trigger expression parsing and evaluation."""

import pytest

from jevotator import TriggerParseError, parse_trigger


def test_argmax_triggers():
    t = parse_trigger("a1")
    assert not t.uses_probability
    assert t.referenced_labels == frozenset({"a1"})
    assert t.matches("a1")
    assert not t.matches("a2")
    assert not t.matches(None)

    t_union = parse_trigger("a1 | a2")
    assert t_union.matches("a1")
    assert t_union.matches("a2")
    assert not t_union.matches("a3")

    t_neg = parse_trigger("!no_assertion")
    assert t_neg.matches("particular")
    assert not t_neg.matches("no_assertion")

    t_neg_union = parse_trigger("!(a1 | a2)")
    assert t_neg_union.matches("a3")
    assert not t_neg_union.matches("a1")
    assert not t_neg_union.matches("a2")

    t_all = parse_trigger("*")
    assert t_all.matches("anything")
    assert t_all.matches(None)


def test_probability_triggers():
    probs = {"episodic": 0.60, "generic": 0.30, "habitual": 0.10}

    t = parse_trigger("generic (>= 0.25)")
    assert t.uses_probability
    assert t.matches("episodic", probs)  # fires even though argmax is episodic!
    assert not parse_trigger("generic (> 0.30)").matches("episodic", probs)

    t_union = parse_trigger("generic | habitual (>= 0.35)")
    assert t_union.matches("episodic", probs)  # 0.30 + 0.10 = 0.40 >= 0.35

    t_neg = parse_trigger("!episodic (>= 0.35)")
    assert t_neg.matches("episodic", probs)  # 1 - 0.60 = 0.40 >= 0.35

    # Battery-level default probability threshold
    t_def = parse_trigger("generic", default=">= 0.25")
    assert t_def.uses_probability
    assert t_def.matches("episodic", probs)


def test_bool_key_coercion_and_errors():
    assert parse_trigger(True).referenced_labels == frozenset({"true"})
    assert parse_trigger(False).referenced_labels == frozenset({"false"})

    with pytest.raises(TriggerParseError):
        parse_trigger("")
    with pytest.raises(TriggerParseError):
        parse_trigger("a1 (>= 1.5)")
    with pytest.raises(TriggerParseError):
        parse_trigger("123bad")
