import io

from ninja import File, NinjaAPI, Schema
from ninja.files import UploadedFile
from pgvector.django import CosineDistance

from rag.chunking import chunk_text, load_pdf_file
from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, TOP_K
from rag.gemini_client import embed_text, generate_answer

from .models import Chunk, Document

api = NinjaAPI()


class QueryRequest(Schema):
    question: str


@api.post("/ingest")
def ingest_pdf(request, file: UploadedFile = File(...)):
    if not file.name.lower().endswith(".pdf"):
        return api.create_response(request, {"error": "Only PDF files are supported."}, status=400)

    text = load_pdf_file(io.BytesIO(file.read()))
    if not text.strip():
        return api.create_response(
            request, {"error": "No extractable text found in the PDF."}, status=400
        )

    chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)

    document = Document.objects.create(filename=file.name)
    for i, chunk in enumerate(chunks):
        embedding = embed_text(chunk, task_type="RETRIEVAL_DOCUMENT")
        Chunk.objects.create(document=document, chunk_index=i, text=chunk, embedding=embedding)

    return {"document_id": document.id, "filename": file.name, "chunks_ingested": len(chunks)}


@api.post("/query")
def query(request, payload: QueryRequest):
    query_embedding = embed_text(payload.question, task_type="RETRIEVAL_QUERY")

    hits = list(
        Chunk.objects.annotate(distance=CosineDistance("embedding", query_embedding))
        .order_by("distance")[:TOP_K]
    )
    if not hits:
        return api.create_response(
            request, {"error": "No ingested documents to search."}, status=404
        )

    context_chunks = [hit.text for hit in hits]
    answer = generate_answer(payload.question, context_chunks, image_paths=[])

    return {
        "answer": answer,
        "sources": [
            {
                "document_id": hit.document_id,
                "chunk_index": hit.chunk_index,
                "distance": float(hit.distance),
            }
            for hit in hits
        ],
    }
