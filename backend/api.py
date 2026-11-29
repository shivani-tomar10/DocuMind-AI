from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.services import (
    DocumentServiceError,
    ask_document,
    upload_document,
)


app = FastAPI(
    title="DocuMind AI",
    description="Intelligent Multi-PDF Research Assistant",
    version="1.4.0",
)


class QuestionRequest(BaseModel):
    question: str
    selected_document: str


@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind AI!",
        "status": "API is running successfully",
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        return ask_document(request.question, request.selected_document)
    except DocumentServiceError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail=error.detail,
        ) from error


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    try:
        return upload_document(file.filename or "", file.file.read())
    except DocumentServiceError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail=error.detail,
        ) from error
    finally:
        file.file.close()
