import hashlib
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.chunking import create_chunks_with_metadata
from backend.embeddings import generate_embeddings
from backend.llm import (
    generate_answer,
    generate_search_queries,
    validate_citations,
)
from backend.pdf_processor import extract_text_from_pdf
from backend.prompts import build_context
from backend.retrieval import (
    expand_retrieved_chunks,
    retrieve_with_rrf,
)
from backend.vector_store import collection, store_chunks


logger = logging.getLogger(__name__)

UPLOAD_FOLDER = Path("data/uploads")
MAX_FILE_SIZE = 10 * 1024 * 1024


class DocumentServiceError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def ask_document(question: str, selected_document: str) -> dict[str, Any]:
    try:
        query = question.strip()
        if not query:
            raise DocumentServiceError(400, "Question cannot be empty.")

        selected_document = Path(selected_document).name
        if not selected_document.lower().endswith(".pdf"):
            raise DocumentServiceError(
                400, "Please select a valid PDF document."
            )

        if not (UPLOAD_FOLDER / selected_document).is_file():
            raise DocumentServiceError(404, "Selected PDF was not found.")

        indexed_documents = collection.get(
            where={"source": selected_document},
            include=["metadatas"],
        )
        if not indexed_documents["ids"]:
            raise DocumentServiceError(
                404,
                "Selected PDF has not been indexed. Please upload it again.",
            )

        alternative_queries = generate_search_queries(query, num_queries=3)
        search_queries = [query]
        for alternative in alternative_queries:
            cleaned_query = alternative.strip()
            if cleaned_query and cleaned_query.casefold() not in {
                item.casefold() for item in search_queries
            }:
                search_queries.append(cleaned_query)

        results = retrieve_with_rrf(
            queries=search_queries,
            top_k=10,
            candidate_k=40,
            per_document=False,
            source=selected_document,
            rerank=False,
        )
        documents = results.get("documents", [[]])
        if not documents or not documents[0]:
            raise DocumentServiceError(
                404,
                "No relevant information found in the selected PDF. "
                "Try another question.",
            )

        expanded_results = expand_retrieved_chunks(results)
        context = build_context(expanded_results)
        answer = generate_answer(query, context)
        metadatas = expanded_results["metadatas"][0]
        answer, invalid_citations = validate_citations(answer, metadatas)

        if answer.strip() == (
            "The information was not found in the uploaded documents."
        ):
            sources = []
        else:
            sources = []
            seen_sources = set()
            for metadata in metadatas:
                source_key = (metadata["source"], metadata["page_number"])
                if (
                    metadata["source"] == selected_document
                    and source_key not in seen_sources
                ):
                    sources.append(metadata)
                    seen_sources.add(source_key)

        return {
            "question": query,
            "selected_document": selected_document,
            "answer": answer,
            "sources": sources,
            "invalid_citations": invalid_citations,
            "search_queries": search_queries,
            "retrieved_chunks": len(results["ids"][0]),
            "expanded_chunks": len(expanded_results["ids"][0]),
        }
    except DocumentServiceError:
        raise
    except Exception as error:
        logger.exception("Question processing failed")
        raise DocumentServiceError(
            500,
            "Something went wrong while processing your question.",
        ) from error


def upload_document(filename: str, file_content: bytes) -> dict[str, Any]:
    pdf_path = None
    try:
        if not filename or not filename.lower().endswith(".pdf"):
            raise DocumentServiceError(400, "Only PDF files are allowed.")
        if not file_content:
            raise DocumentServiceError(400, "Uploaded PDF is empty.")
        if len(file_content) > MAX_FILE_SIZE:
            raise DocumentServiceError(
                413, "File size exceeds the 10 MB limit."
            )

        UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        file_hash = hashlib.sha256(file_content).hexdigest()
        for existing_file in UPLOAD_FOLDER.glob("*.pdf"):
            existing_hash = hashlib.sha256(
                existing_file.read_bytes()
            ).hexdigest()
            if existing_hash == file_hash:
                return {
                    "message": "This PDF has already been uploaded.",
                    "filename": existing_file.name,
                    "duplicate": True,
                    "sha256": file_hash,
                }

        original_name = Path(filename).name
        unique_name = f"{Path(original_name).stem}_{uuid4().hex[:8]}.pdf"
        pdf_path = UPLOAD_FOLDER / unique_name
        pdf_path.write_bytes(file_content)

        pages = extract_text_from_pdf(pdf_path)
        if not pages or not any(page["text"].strip() for page in pages):
            raise DocumentServiceError(
                400, "Invalid PDF or no extractable text found."
            )

        chunks = create_chunks_with_metadata(pages)
        if not chunks:
            raise DocumentServiceError(
                400, "No text chunks could be created."
            )

        embeddings = generate_embeddings(chunks)
        store_chunks(chunks, embeddings)
        return {
            "message": "PDF uploaded and processed successfully!",
            "filename": unique_name,
            "pages_processed": len(pages),
            "chunks_created": len(chunks),
            "duplicate": False,
            "sha256": file_hash,
        }
    except DocumentServiceError:
        if pdf_path and pdf_path.exists():
            pdf_path.unlink()
        raise
    except Exception as error:
        logger.exception("PDF processing failed")
        if pdf_path and pdf_path.exists():
            pdf_path.unlink()
        raise DocumentServiceError(
            500,
            "PDF processing failed. Please check the file and try again.",
        ) from error
