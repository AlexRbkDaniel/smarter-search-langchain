import json
import logging
import urllib.request
from pathlib import Path
from typing import Optional, List

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

DATA_DIR = Path(__file__).parents[2] / "resources" / "data"


def load_document(url: str, filename: str) -> List[Document]:
    destination = DATA_DIR / filename
    if not destination.exists():
        urllib.request.urlretrieve(url, destination)
    if destination.suffix == ".pdf":
        return PyPDFLoader(str(destination)).load()
    return TextLoader(str(destination)).load()


def load_json_documents(filename: str) -> List[Document]:
    path = DATA_DIR / filename
    with open(path, "r") as f:
        entries = json.load(f)
    return [Document(page_content=e["page_content"], metadata=e["metadata"]) for e in entries]


def split_documents(data, chunk_size, chunk_overlap) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_documents(data)


def get_embeddings(
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        truncate_input_tokens: Optional[int] = 3,
) -> HuggingFaceEmbeddings:
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    if truncate_input_tokens is not None:
        embeddings._client.max_seq_length = truncate_input_tokens

    return embeddings
