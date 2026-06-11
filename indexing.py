from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from loading import load_document
from chunking import word_chunks


QDRANT_PATH = "./Qdrant_storage"
COLLECTION_NAME = "animals_milkyway_policies"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_index(chunks):
    print("Loading embedding model...")
    embedder = HuggingFaceEmbeddings(model_name = EMBED_MODEL_NAME)

    print("Loading Chunks in to Qdrant ...")
    vector_store = QdrantVectorStore.from_documents(
        documents = chunks,
        embedding=embedder,
        path = QDRANT_PATH,
        collection_name = COLLECTION_NAME,
    )
    print("Index Built Successfully")
    return vector_store

if __name__ == "__main__":
    docs = load_document("animals_milkyway_policies.txt")
    chunks = word_chunks(docs)
    build_index(chunks)
    