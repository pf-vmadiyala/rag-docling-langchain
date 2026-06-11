from langchain_community.document_loaders import TextLoader

def load_document(filepath: str):
    loader = TextLoader(filepath)
    docs = loader.load()
    print(f"Loaded {len(docs)} document(s)")
    print(f" Characters: {len(docs[0].page_content):,}")
    return docs

if __name__ == "__main__":
    docs = load_document("animals_milkyway_policies.txt")
    print("\n --- Preview ----")
    print(docs[0].page_content[:300])
    
