
from indexing import QDRANT_PATH
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

QDRANT_PATH = "./Qdrant_storage"
COLLECTION_NAME = "animals_milkyway_policies"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_retriever():
    embedder = HuggingFaceEmbeddings(model_name = EMBED_MODEL_NAME)
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embedder,
        path = QDRANT_PATH,
        collection_name = COLLECTION_NAME,
    )
    return vector_store.as_retriever(search_kwargs={"k": 8})

if __name__ == "__main__":
    retriever = load_retriever()
    query = "Tell me about a Dog"
    docs = retriever.invoke(query)
    for i, doc in enumerate(docs):
        print(f"[Result {i}]: {doc.page_content[:200]}\n")    