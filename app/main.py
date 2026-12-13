from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock

import logging
import requests

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from app.rag_pipeline import RAGPipeline


BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = BASE_DIR / "data" / "documents"

DOCUMENT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MAX_FILE_SIZE = 10 * 1024 * 1024

rag_lock = RLock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Initializing RAG Assistant")

    app.state.rag = RAGPipeline()

    indexed_documents = set(
        app.state.rag.get_documents()
    )

    for file_path in sorted(DOCUMENT_DIR.iterdir()):

        if not file_path.is_file():

            continue

        if file_path.suffix.lower() != ".pdf":

            continue

        if file_path.name in indexed_documents:

            continue

        try:

            app.state.rag.add_document(file_path)

            logger.info(
                "Indexed document: %s",
                file_path.name
            )

        except Exception:

            logger.exception(
                "Failed to index: %s",
                file_path.name
            )

    logger.info("RAG Assistant initialized")

    yield

    logger.info("Shutting down RAG Assistant")


app = FastAPI(
    title="Enterprise RAG Assistant",
    description="AI-powered enterprise document assistant",
    version="1.0.0",
    lifespan=lifespan
)


class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=5000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )

    threshold: float = Field(
        default=0.35,
        ge=0,
        le=1
    )


class Source(BaseModel):

    text: str

    source: str

    page: int

    chunk_id: int

    score: float


class AnswerResponse(BaseModel):

    answer: str

    sources: list[Source]


@app.get("/")
def home():

    return {
        "message": "Enterprise RAG Assistant API",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
def health():

    initialized = hasattr(
        app.state,
        "rag"
    )

    return {
        "status": (
            "healthy"
            if initialized
            else "unavailable"
        ),
        "rag_initialized": initialized
    }


@app.get("/documents")
def get_documents():

    with rag_lock:

        documents = app.state.rag.get_documents()

        total_chunks = app.state.rag.get_total_chunks()

    return {
        "documents": documents,
        "total_documents": len(documents),
        "total_chunks": total_chunks,
        "persistent_storage": True
    }


@app.get("/stats")
def get_statistics():

    with rag_lock:

        documents = app.state.rag.get_documents()

        total_chunks = app.state.rag.get_total_chunks()

    return {
        "total_documents": len(documents),
        "total_chunks": total_chunks,
        "embedding_dimension": 384,
        "embedding_model": "all-MiniLM-L6-v2",
        "vector_store": "FAISS",
        "persistent_storage": True
    }


@app.post("/upload")
def upload_document(file: UploadFile = File(...)):

    filename = file.filename or ""

    filename = Path(
        filename.replace("\\", "/")
    ).name

    if (
        not filename
        or ":" in filename
        or not filename.lower().endswith(".pdf")
    ):

        raise HTTPException(
            status_code=400,
            detail="Only valid PDF files are supported."
        )

    content = file.file.read(
        MAX_FILE_SIZE + 1
    )

    if len(content) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 10 MB."
        )

    if not content.startswith(b"%PDF-"):

        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    file_path = DOCUMENT_DIR / filename

    if file_path.resolve().parent != DOCUMENT_DIR.resolve():

        raise HTTPException(
            status_code=400,
            detail="Invalid document path."
        )

    with rag_lock:

        if (
            file_path.exists()
            or filename in app.state.rag.get_documents()
        ):

            raise HTTPException(
                status_code=409,
                detail="Document already exists."
            )

        try:

            file_path.write_bytes(content)

            result = app.state.rag.add_document(
                file_path
            )

            logger.info(
                "Document uploaded: %s",
                filename
            )

            return result

        except (ValueError, PdfReadError):

            file_path.unlink(missing_ok=True)

            raise HTTPException(
                status_code=400,
                detail="PDF is unreadable or contains no text."
            )

        except Exception:

            logger.exception(
                "Document processing failed"
            )

            raise HTTPException(
                status_code=500,
                detail="Document processing failed."
            )


@app.delete("/documents/{filename}")
def delete_document(filename: str):

    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ":" in filename
        or not filename.lower().endswith(".pdf")
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid document filename."
        )

    file_path = DOCUMENT_DIR / filename

    if file_path.resolve().parent != DOCUMENT_DIR.resolve():

        raise HTTPException(
            status_code=400,
            detail="Invalid document path."
        )

    with rag_lock:

        if filename not in app.state.rag.get_documents():

            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        try:

            result = app.state.rag.delete_document(
                filename
            )

            if result["status"] != "success":

                raise RuntimeError(
                    "Vector deletion failed."
                )

            file_deleted = file_path.is_file()

            file_path.unlink(missing_ok=True)

            logger.info(
                "Document deleted: %s",
                filename
            )

            return {
                "status": "success",
                "source": filename,
                "chunks_removed": result["chunks_removed"],
                "total_chunks": result["total_chunks"],
                "file_deleted": file_deleted,
                "message": "Document removed successfully."
            }

        except Exception:

            logger.exception(
                "Document deletion failed"
            )

            raise HTTPException(
                status_code=500,
                detail="Document deletion failed."
            )


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        with rag_lock:

            response = app.state.rag.ask(
                question,
                top_k=request.top_k,
                threshold=request.threshold
            )

        return response

    except requests.exceptions.Timeout:

        raise HTTPException(
            status_code=504,
            detail="The AI model took too long to respond."
        )

    except requests.exceptions.ConnectionError:

        raise HTTPException(
            status_code=503,
            detail="Unable to connect to Ollama."
        )

    except requests.exceptions.RequestException:

        raise HTTPException(
            status_code=502,
            detail="Error communicating with the AI model."
        )

    except Exception:

        logger.exception(
            "Question answering failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the question."
        )