"""Decode JSON without duplicate keys or nonstandard numeric constants."""

import json


def _unique_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON key {key!r}")
        data[key] = value
    return data


def _invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def loads(text):
    return json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )
