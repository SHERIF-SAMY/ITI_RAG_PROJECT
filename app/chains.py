from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from .retriever import get_retriever
from .config import OPENROUTER_API_KEY, MODEL_NAME, OPENROUTER_BASE
from .guardrails import guardrail_check


def build_qa_chain():
    retriever = get_retriever()

    llm = ChatOpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE,
        model=MODEL_NAME,
        temperature=0,
        default_headers={
            "HTTP-Referer": "http://localhost",
            "X-Title": "Smart Contract Assistant"
        }
    )


    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    return qa


def ask_question(query):
    allowed, message = guardrail_check(query)
    if not allowed:
        return message

    try:
        qa_chain = build_qa_chain()
        result = qa_chain.invoke({"query": query})

        answer = result["result"]
        sources = "\n\n".join(
            [doc.page_content[:300] for doc in result["source_documents"]]
        )

        return f"{answer}\n\n---\n📚 Sources:\n{sources}"
    except Exception as e:
        # Check if it's the specific "No document uploaded" error from retriever
        if "No document uploaded" in str(e):
            return "Error: No documents uploaded yet. Please upload a document first."
        # Otherwise return the actual error message for debugging
        return f"Error: {str(e)}"
