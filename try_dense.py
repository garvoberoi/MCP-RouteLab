from mcp_routelab.catalog.loader import load_mcp_tools_dataset
from mcp_routelab.config import get_settings
from mcp_routelab.logging_conf import configure_logging
from mcp_routelab.retrieval.bm25 import BM25Retriever
from mcp_routelab.retrieval.dense import DenseRetriever
from mcp_routelab.retrieval.embedding import SentenceTransformerEncoder

settings = get_settings()
configure_logging(settings)
tools = load_mcp_tools_dataset(settings.catalog_path)

bm25 = BM25Retriever(tools)
dense = DenseRetriever(tools, SentenceTransformerEncoder(settings.embedding_model))

for query in [
    "search github repositories",
    "send a message to a slack channel",
    "convert a pdf to text",
]:
    for retriever in (bm25, dense):
        print(f"\n{retriever.name}: {query}")
        for hit in retriever.search(query, k=3):
            print("  ", hit.rank, round(hit.score, 2), hit.tool_id)

target = "GitHub::search_repositories"
for retriever in (bm25, dense):
    ranks = {h.tool_id: h.rank for h in retriever.search("search github repositories", k=len(tools))}
    print(f"\n{retriever.name} rank of {target}: {ranks[target]}")