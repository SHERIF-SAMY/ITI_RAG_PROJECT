from fastapi import FastAPI, UploadFile, File
import shutil
import os
from .ingestion import ingest_document
from .chains import ask_question
from .config import UPLOAD_DIR

app = FastAPI()

os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    num_chunks = ingest_document(file_path)

    return {"message": f"Document ingested with {num_chunks} chunks."}


@app.get("/ask")
def ask(query: str):
    try:
        answer = ask_question(query)
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error: {str(e)}"}

