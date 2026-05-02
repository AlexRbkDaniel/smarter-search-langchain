import logging

from src.retriever.vector_store_backend_retriever import VectorStoreBackendRetriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def print_results(label: str, docs: list) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    if not docs:
        print("  No results found.")
    for i, doc in enumerate(docs, start=1):
        print(f"\n  [{i}] {doc.page_content.strip()}")
    print()

default_query = "email policy"

logger.info("Initialising VectorStoreBackendRetriever")
retriever = VectorStoreBackendRetriever()

print_results("Simple Similarity Search", retriever.simple_similarity_search(default_query))
print_results("MMR Search", retriever.mmr_search(default_query))
print_results("Similarity Score Threshold Search", retriever.similarity_score_threshold_retrieval(default_query))