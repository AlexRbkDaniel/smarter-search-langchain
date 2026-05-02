import logging

from langchain_classic.retrievers.multi_query import MultiQueryRetriever as LangChainMultiQueryRetriever
from langchain_community.vectorstores import Chroma

from src.llm.llm_loader import LLMLoader
from src.utils.helpers import split_documents, get_embeddings, load_document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)


class MultiQueryRetriever:
    default_pdf_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ioch1wsxkfqgfLLgmd-6Rw/langchain-paper.pdf"
    default_file_name = "langchain_paper.pdf"

    def __init__(self, pdf_url=default_pdf_url, file_name=default_file_name):
        logger.info("Loading PDF document from: %s", pdf_url)
        documents = load_document(pdf_url, file_name)
        logger.info("Loaded %d page(s)", len(documents))

        logger.info("Splitting into chunks")
        chunks = split_documents(documents, chunk_size=1000, chunk_overlap=20)
        logger.info("Created %d chunks", len(chunks))

        logger.info("Loading embeddings model")
        embedding = get_embeddings()

        logger.info("Building Chroma vector store")
        vectordb = Chroma.from_documents(chunks, embedding)

        logger.info("Initialising MultiQueryRetriever with LLM")
        llm = LLMLoader().load()
        self.__retriever = LangChainMultiQueryRetriever.from_llm(
            retriever=vectordb.as_retriever(),
            llm=llm,
        )
        logger.info("MultiQueryRetriever ready")

    def search(self, query: str) -> list:
        logger.info("Multi-query search: '%s'", query)
        return self.__retriever.invoke(query)
