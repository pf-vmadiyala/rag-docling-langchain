from langchain_text_splitters import RecursiveCharacterTextSplitter
from loading import load_document

def word_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " "],
        chunk_size=50,
        chunk_overlap=0,
        # Split by words and count each word as a token
        length_function= lambda text: len(text.split(" "))
    )
    
    chunks = splitter.split_documents(docs)
    return chunks

if __name__ == "__main__":
    docs = load_document("animals_milkyway_policies.txt")
    chunks = word_chunks(docs)
    print("\n --- Number of chunks ---")
    print(f"Total Chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks[:5]):
        print("\n")
        print("Chunk #", i+1)
        print(chunk.page_content[:200])
        print("------------------------")
        