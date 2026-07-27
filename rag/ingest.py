from rag.chunking import chunk_text, load_text_file
from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR, IMAGES_DIR, STORE_PATH
from rag.gemini_client import caption_image, embed_text
from rag.store import VectorStore


def main():
    store = VectorStore()

    text_chunk_count = 0
    for doc_path in sorted(DOCS_DIR.glob("*.txt")):
        text = load_text_file(doc_path)
        chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        for i, chunk in enumerate(chunks):
            embedding = embed_text(chunk, task_type="RETRIEVAL_DOCUMENT")
            store.add(
                text=chunk,
                embedding=embedding,
                source=doc_path.name,
                item_type="text",
                metadata={"chunk_index": i},
            )
            text_chunk_count += 1
        print(f"Indexed {len(chunks)} chunk(s) from {doc_path.name}")

    image_count = 0
    for image_path in sorted(IMAGES_DIR.glob("*.png")):
        caption = caption_image(str(image_path))
        embedding = embed_text(caption, task_type="RETRIEVAL_DOCUMENT")
        store.add(
            text=caption,
            embedding=embedding,
            source=str(image_path),
            item_type="image",
            metadata={"caption": caption, "path": str(image_path)},
        )
        image_count += 1
        print(f"Indexed image {image_path.name}")

    store.save(STORE_PATH)
    print(f"\nDone. Indexed {text_chunk_count} text chunk(s) and {image_count} image(s).")
    print(f"Vector store saved to {STORE_PATH}")


if __name__ == "__main__":
    main()
