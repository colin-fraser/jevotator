"""YAML loading helpers that keep bare yes/no/on/off as strings (YAML 1.2 style)."""

from __future__ import annotations

import re
from typing import Any

import yaml


class _CoreSafeLoader(yaml.SafeLoader):
    """SafeLoader subclass that only treats true/false as booleans (not yes/no/on/off)."""


# Copy implicit resolvers so we don't mutate yaml.SafeLoader globally.
_CoreSafeLoader.yaml_implicit_resolvers = {
    k: list(v) for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}

_BOOL_TAG = "tag:yaml.org,2002:bool"
_YAML12_BOOL_RE = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")

for _first_char in list(_CoreSafeLoader.yaml_implicit_resolvers):
    _CoreSafeLoader.yaml_implicit_resolvers[_first_char] = [
        (tag, regex)
        for tag, regex in _CoreSafeLoader.yaml_implicit_resolvers[_first_char]
        if tag != _BOOL_TAG
    ]

for _ch in ("t", "T", "f", "F"):
    _CoreSafeLoader.yaml_implicit_resolvers.setdefault(_ch, []).append(
        (_BOOL_TAG, _YAML12_BOOL_RE)
    )


def load_yaml(text: str) -> Any:
    """Parse YAML keeping bare yes/no/on/off as strings."""
    return yaml.load(text, Loader=_CoreSafeLoader)
