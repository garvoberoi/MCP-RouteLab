"""Text normalisation shared by the lexical retrieval strategies."""

import re

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split camelCase, and keep runs of letters and digits."""
    return _TOKEN.findall(_CAMEL_BOUNDARY.sub(" ", text).lower())
