"""Checks on what an edit means, as opposed to where it is."""

from .text import (
    TextCheckError,
    TextLine,
    TextReader,
    available_readers,
    check_text,
    get_reader,
    verify_text,
)

__all__ = [
    "TextCheckError",
    "TextLine",
    "TextReader",
    "available_readers",
    "check_text",
    "get_reader",
    "verify_text",
]
