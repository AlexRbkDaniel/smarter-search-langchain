import logging

from src.retriever.self_query_retriever import SelfQueryRetriever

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
        print(f"       Metadata: {doc.metadata}")
    print()


logger.info("Initialising SelfQueryRetriever")
retriever = SelfQueryRetriever()

# Filter only — no semantic query, just metadata constraint
print_results(
    "I want to watch a movie rated higher than 8.5",
    retriever.search("I want to watch a movie rated higher than 8.5"),
)

# Query + filter — semantic match combined with metadata constraint
print_results(
    "Has Greta Gerwig directed any movies about women",
    retriever.search("Has Greta Gerwig directed any movies about women"),
)

# Composite filter — multiple metadata constraints
print_results(
    "What's a highly rated (above 8.5) science fiction film?",
    retriever.search("What's a highly rated (above 8.5) science fiction film?"),
)
