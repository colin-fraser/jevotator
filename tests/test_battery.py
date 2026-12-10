"""Tests for Battery YAML parsing and static validation."""

import pytest

from jevotator import Battery, BatteryValidationError, QuestionIndex, parse_question


def _sample_index() -> QuestionIndex:
    return QuestionIndex(
        {
            "q1": parse_question("Q1 on {{unit}}?\n\n- yes: Yes\n- no: No", "q1"),
            "q2": parse_question("Q2?\n\n- a1: A1\n- a2: A2", "q2"),
            "q3": parse_question("Q3?\n\n- x: X\n- y: Y", "q3"),
            "q4": parse_question("Q4?\n\n- p: P\n- q: Q", "q4"),
        }
    )


def test_bare_list_syntax():
    yaml_str = """
- q1
- q2:
    a1: q3
- q4
"""
    bat = Battery.from_yaml_str(yaml_str, name="minimal")
    assert [n.alias for n in bat.roots] == ["q1", "q2", "q4"]
    assert len(bat.roots[1].branches) == 1
    assert bat.roots[1].branches[0].trigger.referenced_labels == frozenset({"a1"})
    assert [c.alias for c in bat.roots[1].branches[0].children] == ["q3"]
    bat.validate(_sample_index(), input_columns={"unit", "sentence"})


def test_yaml12_yes_no_keys_stay_strings():
    yaml_str = """
- q1:
    yes: q2
    no: q4
"""
    bat = Battery.from_yaml_str(yaml_str)
    triggers = [br.trigger.raw for br in bat.roots[0].branches]
    assert triggers == ["yes", "no"]
    bat.validate(_sample_index(), input_columns={"unit", "sentence"})


def test_explicit_node_with_alias_and_params():
    yaml_str = """
id: row_id
state: [sentence]
params:
  unit: sentence
questions:
  - question: q1
    as: q1_sent
    then:
      yes: q3
  - question: q1
    as: q1_para
    with:
      unit: paragraph
"""
    bat = Battery.from_yaml_str(yaml_str)
    idx = _sample_index()
    bat.validate(idx, input_columns={"row_id", "sentence"})
    assert [a for a, _ in bat.unique_aliases()] == ["q1_sent", "q3", "q1_para"]

    row = {"row_id": "1", "sentence": "Hello.", "extra": "ignored"}
    assert bat.extract_state(row) == {"sentence": "Hello."}
    assert bat.resolve_params(bat.roots[0], idx["q1"], row)["unit"] == "sentence"
    assert bat.resolve_params(bat.roots[1], idx["q1"], row)["unit"] == "paragraph"


def test_validation_catches_errors():
    idx = _sample_index()

    # Unknown question
    with pytest.raises(BatteryValidationError, match="Unknown question 'nope'"):
        Battery.from_yaml_str("- nope").validate(idx)

    # Invalid branch choice label
    with pytest.raises(BatteryValidationError, match="unknown choice"):
        Battery.from_yaml_str("- q2:\n    nonexistent: q3").validate(idx)

    # Probability trigger on backend without probabilities
    bat_prob = Battery.from_yaml_str("- q2:\n    a1 (>= 0.3): q3")
    with pytest.raises(BatteryValidationError, match="does not provide probabilities"):
        bat_prob.validate(idx, supports_probabilities=False)

    # Missing required parameter
    with pytest.raises(BatteryValidationError, match="requires parameter"):
        Battery.from_yaml_str("- q1").validate(idx, input_columns={"sentence"})

    # Conflicting duplicate alias
    dup_yaml = """
- question: q1
  as: shared
  with: { unit: sentence }
- question: q1
  as: shared
  with: { unit: paragraph }
"""
    with pytest.raises(BatteryValidationError, match="Duplicate alias"):
        Battery.from_yaml_str(dup_yaml).validate(idx, input_columns={"sentence"})
