import logging

from src.retriever.multi_query_retriever import MultiQueryRetriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def print_results(query: str, docs: list) -> None:
    print(f"\n{'=' * 60}")
    print(f"  Query: {query}")
    print(f"{'=' * 60}")
    if not docs:
        print("  No results found.")
    for i, doc in enumerate(docs, start=1):
        print(f"\n  [{i}] {doc.page_content.strip()}")
    print()


default_query = "What does the paper say about langchain?"

logger.info("Initialising MultiQueryRetriever")
retriever = MultiQueryRetriever()

results = retriever.search(default_query)
print_results(default_query, results)
