import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from retrieval import load_retriever

load_dotenv()

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an AI Assistant, Use Only the context given below, Say I dont know if you are not sure about the answer."),
    ("user", "Context:\n{context}\n\nQuestion: {question}")
])

def format_docs(docs):
    return "\n\n--\n\n".join(
        f"[{i + 1}]: {d.page_content}" for i, d in enumerate(docs)
    )

def build_rag_chain():
    retriever = load_retriever()
    llm = ChatGroq(model=os.environ.get("GROQ_MODEL"), temperature=0)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()} | RAG_PROMPT | llm
    )
    return rag_chain

def start_chat():
    rag = build_rag_chain()

    while True:
        query = input("Your Question: ").strip()
        if not query or query.lower() in ("quit", "exit", "q"):
            break
        response = rag.invoke(query)
        print("\nAI Assistant: " + str(response.content))
        print("=" * 20)

if __name__ == "__main__":
    start_chat()


