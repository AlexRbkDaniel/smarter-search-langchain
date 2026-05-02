import logging

from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever as LangChainSelfQueryRetriever
from langchain_community.query_constructors.chroma import ChromaTranslator
from langchain_community.vectorstores import Chroma
from langchain_core.structured_query import Comparison

from src.llm.llm_loader import LLMLoader
from src.utils.helpers import get_embeddings, load_json_documents

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

METADATA_FIELD_INFO = [
    AttributeInfo(
        name="genre",
        description="The genre of the movie. One of ['science fiction', 'comedy', 'drama', 'thriller', 'romance', 'action', 'animated']",
        type="string",
    ),
    AttributeInfo(
        name="year",
        description="The year the movie was released",
        type="integer",
    ),
    AttributeInfo(
        name="director",
        description="The name of the movie director",
        type="string",
    ),
    AttributeInfo(
        name="rating",
        description="A 1-10 rating for the movie",
        type="float",
    ),
]

DOCUMENT_CONTENT_DESCRIPTION = "Brief summary of a movie."

NUMERIC_OPERATORS = {"$gt", "$gte", "$lt", "$lte"}


class _CoercingChromaTranslator(ChromaTranslator):
    """ChromaTranslator that coerces LLM-returned string values to native numeric types,
    required by chromadb 1.x strict type validation."""

    def visit_comparison(self, comparison: Comparison) -> dict:
        result = super().visit_comparison(comparison)
        for filter_dict in result.values():
            for op, val in filter_dict.items():
                if op in NUMERIC_OPERATORS and isinstance(val, str):
                    try:
                        filter_dict[op] = int(val) if val.isdigit() else float(val)
                    except ValueError:
                        pass
        return result


class SelfQueryRetriever:
    default_file_name = "movies.json"

    def __init__(self, file_name=default_file_name):
        logger.info("Loading movie documents from: %s", file_name)
        documents = load_json_documents(file_name)
        logger.info("Loaded %d document(s)", len(documents))

        logger.info("Loading embeddings model")
        embedding = get_embeddings()

        logger.info("Building Chroma vector store")
        vectordb = Chroma.from_documents(documents, embedding)

        logger.info("Initialising SelfQueryRetriever with LLM")
        llm = LLMLoader().load()
        self.__retriever = LangChainSelfQueryRetriever.from_llm(
            llm,
            vectordb,
            DOCUMENT_CONTENT_DESCRIPTION,
            METADATA_FIELD_INFO,
            structured_query_translator=_CoercingChromaTranslator(),
        )
        logger.info("SelfQueryRetriever ready")

    def search(self, query: str) -> list:
        logger.info("Self-query search: '%s'", query)
        return self.__retriever.invoke(query)
