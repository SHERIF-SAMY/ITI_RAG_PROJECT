import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from .config import VECTOR_DB_PATH, EMBEDDING_MODEL


def get_retriever():
    if not os.path.exists(VECTOR_DB_PATH):
        raise Exception("No document uploaded yet. Please upload first.")
    
    print(f"[DEBUG] Loading from: {VECTOR_DB_PATH}")
    print(f"[DEBUG] Files in directory: {os.listdir(VECTOR_DB_PATH)}")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    print(f"[DEBUG] Vectorstore loaded successfully")

    return vectorstore.as_retriever(search_kwargs={"k": 4})
