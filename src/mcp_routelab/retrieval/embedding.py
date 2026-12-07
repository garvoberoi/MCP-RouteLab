"""Text encoders used by dense retrieval."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from mcp_routelab.errors import MissingDependencyError


class Encoder(Protocol):
    """Anything that turns texts into a 2-D array, one row per text."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Encoder backed by a sentence-transformers model, downloaded on first use."""

    def __init__(self, model_name: str, batch_size: int = 64) -> None:
        try:
            # Imported here so the heavy dependency is only needed when this class is used.
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise MissingDependencyError(
                'Dense retrieval needs the optional extra: pip install "mcp-routelab[embeddings]"'
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
