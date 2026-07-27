from rag.config import STORE_PATH, TOP_K
from rag.gemini_client import embed_text, generate_answer
from rag.store import VectorStore


def load_store() -> VectorStore:
    if not STORE_PATH.exists():
        raise SystemExit(
            f"No vector store found at {STORE_PATH}. Run `python -m rag.ingest` first."
        )
    return VectorStore.load(STORE_PATH)


def answer_question(store: VectorStore, question: str) -> str:
    query_embedding = embed_text(question, task_type="RETRIEVAL_QUERY")
    hits = store.search(query_embedding, top_k=TOP_K)

    print("\nRetrieved:")
    for hit in hits:
        print(f"  [{hit['score']:.3f}] {hit['type']:5s} {hit['source']}")

    text_chunks = [hit["text"] for hit in hits if hit["type"] == "text"]
    image_paths = [hit["metadata"]["path"] for hit in hits if hit["type"] == "image"]

    # Image entries store their Gemini-generated caption as `text`; include it too so
    # the model has the caption plus the raw image bytes passed in generate_answer.
    text_chunks += [hit["text"] for hit in hits if hit["type"] == "image"]

    return generate_answer(question, text_chunks, image_paths)


def main():
    store = load_store()
    print("RAG query REPL. Type a question (or 'quit' to exit).")
    while True:
        question = input("\nAsk a question: ").strip()
        if not question or question.lower() in {"quit", "exit"}:
            break
        answer = answer_question(store, question)
        print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
