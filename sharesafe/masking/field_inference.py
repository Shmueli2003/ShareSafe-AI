"""Infer which field a region holds from its visible label (owner: Yarin's agent, by 21.12).

Input is only the label text visible next to a region, e.g. "ת.ז." next to a
black box. Never the label file's ground-truth field type (rule 1).
"""

from __future__ import annotations


def infer_field_type(label_text: str | None) -> str | None:
    """Return a field type from contracts.FIELD_TYPES, or None if unknown.

    STUB (task #1 skeleton): always returns None, which means "unknown field,
    every route tries it". Yarin's agent replaces it with the label variants of
    CLAUDE.md section 8 (ת.ז., ת"ז, תעודת זהות, מספר זהות, ...).
    """
    return None
