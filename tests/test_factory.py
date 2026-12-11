import numpy as np
import pytest

from mcp_routelab.config import Settings
from mcp_routelab.retrieval import factory
from mcp_routelab.retrieval.bm25 import BM25Retriever
from mcp_routelab.retrieval.dense import DenseRetriever
from mcp_routelab.retrieval.hybrid import HybridRetriever


@pytest.fixture
def created_encoders(monkeypatch):
    created = []

    class FakeEncoder:
        def __init__(self, model_name):
            created.append(model_name)

        def encode(self, texts):
            return np.array([[len(t), t.count("a") + 1] for t in texts], dtype=np.float32)

    monkeypatch.setattr(factory, "SentenceTransformerEncoder", FakeEncoder)
    return created


def test_bm25_alone_never_loads_an_embedding_model(sample_tools, created_encoders):
    retrievers = factory.build_retrievers(["bm25"], sample_tools, Settings(_env_file=None))
    assert isinstance(retrievers[0], BM25Retriever)
    assert created_encoders == []


def test_order_is_kept_and_the_dense_index_is_shared(sample_tools, created_encoders):
    retrievers = factory.build_retrievers(
        ["hybrid", "bm25", "dense"], sample_tools, Settings(_env_file=None)
    )
    assert [type(r) for r in retrievers] == [HybridRetriever, BM25Retriever, DenseRetriever]
    assert len(created_encoders) == 1


def test_the_configured_embedding_model_is_used(sample_tools, created_encoders):
    settings = Settings(_env_file=None, embedding_model="some/model")
    factory.build_retrievers(["dense"], sample_tools, settings)
    assert created_encoders == ["some/model"]


def test_unknown_names_are_rejected(sample_tools):
    with pytest.raises(ValueError, match="Unknown"):
        factory.build_retrievers(["magic"], sample_tools, Settings(_env_file=None))
