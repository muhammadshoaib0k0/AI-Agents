import mimetypes
from pathlib import Path

from google import genai
from google.genai import types

from rag.config import EMBEDDING_MODEL, GEMINI_API_KEY, GENERATION_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)


def embed_text(text: str, task_type: str) -> list[float]:
    """task_type is 'RETRIEVAL_DOCUMENT' at ingest time, 'RETRIEVAL_QUERY' at query time.

    Gemini embeds queries and documents asymmetrically, so using the matching
    task_type on each side measurably improves retrieval quality.
    """
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return result.embeddings[0].values


def _image_part(image_path: str) -> types.Part:
    mime_type, _ = mimetypes.guess_type(image_path)
    data = Path(image_path).read_bytes()
    return types.Part.from_bytes(data=data, mime_type=mime_type or "image/png")


def caption_image(image_path: str) -> str:
    prompt = (
        "Describe this financial chart precisely. Include every visible number, "
        "axis label, legend entry, and trend so the description alone could answer "
        "questions about the chart's data."
    )
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=[prompt, _image_part(image_path)],
    )
    return response.text


def generate_answer(question: str, context_chunks: list[str], image_paths: list[str]) -> str:
    context_text = "\n\n".join(context_chunks)
    prompt = (
        "Answer the question using only the following context. "
        "If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}"
    )
    contents = [prompt] + [_image_part(p) for p in image_paths]
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=contents,
    )
    return response.text
