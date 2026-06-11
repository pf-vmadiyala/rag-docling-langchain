
from langchain_text_splitters import sentence_transformers
from langchain_docling.loader import DoclingLoader
from docling.chunking import HybridChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

QDRANT_PATH = "./Qdrant_storage"
COLLECTION_NAME = "animals_milkyway_policies"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_and_chunk_pdf(pdf_file_path: str):

    chunk = HybridChunker(
        tokenizer=EMBED_MODEL_NAME,
        max_tokens = 256  # 256 is a default value, if you would like stick to 256 you dont need to mention this parameter 
    )
    
    loader = DoclingLoader(
        file_path = pdf_file_path,
        chunker=chunk
    )
    docs = loader.load()
    print("Number of Chunks", len(docs))
    return docs

def build_index(chunks):
    embedder = HuggingFaceEmbeddings(model_name = EMBED_MODEL_NAME)
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embedder,
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
    )
        
    

if __name__ == "__main__":
    PDF_FILE = "AtliqAI_HR_Policies.pdf"

    chunks = load_and_chunk_pdf(PDF_FILE)
    for i, chunk in enumerate(chunks):
        print(f"\n-----CHunk {i + 1}-----")
        # print(f"Metadata: {chunk.metadata}")
        print(f"Content: \n{chunk.page_content[:300]}")
        print("=" * 50)
    build_index(chunks)






    