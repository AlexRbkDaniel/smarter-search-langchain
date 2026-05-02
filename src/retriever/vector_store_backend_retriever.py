import logging

from langchain_community.vectorstores import Chroma

from src.utils.helpers import split_documents, get_embeddings, load_document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStoreBackendRetriever:
    default_data_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/MZ9z1lm-Ui3YBp3SYWLTAQ/companypolicies.txt"
    default_file_name = "company_policies.txt"

    def __init__(self, data_url=default_data_url, file_name=default_file_name):
        logger.info("Loading document from: %s", data_url)
        documents = load_document(data_url, file_name)

        logger.info("Splitting %d document(s) into chunks", len(documents))
        chunks = split_documents(documents, chunk_size=200, chunk_overlap=20)
        logger.info("Created %d chunks", len(chunks))

        logger.info("Loading embeddings model")
        embedding = get_embeddings()

        logger.info("Building Chroma vector store")
        self.__vectordb = Chroma.from_documents(chunks, embedding)
        logger.info("Vector store ready")

    # Returns the single most similar document to the query
    def simple_similarity_search(self, query: str) -> list:
        retriever = self.__vectordb.as_retriever(search_kwargs={"k": 1})
        return retriever.invoke(query)

    # Returns diverse results by penalising redundant documents
    def mmr_search(self, query: str) -> list:
        retriever = self.__vectordb.as_retriever(search_type="mmr")
        return retriever.invoke(query)

    # Returns only documents above the similarity score threshold
    def similarity_score_threshold_retrieval(self, query: str, similarity_threshold: float = 0.4) -> list:
        retriever = self.__vectordb.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": similarity_threshold},
        )
        return retriever.invoke(query)
