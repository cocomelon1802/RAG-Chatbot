import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from openai import OpenAI
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    source: str
    text: str
    embedding: list[float]
    page: int | None = None  # page number for PDFs


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return OpenAI(api_key=api_key)


def get_project_paths(base_dir: Path) -> tuple[Path, Path]:
    data_dir = base_dir / "data"
    index_path = base_dir / "storage" / "index.json"
    return data_dir, index_path


def read_document(path: Path) -> list[tuple[str, int | None]]:
    """Return list of (text, page_number) tuples. page_number is None for non-PDFs."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((text, i))
        return pages
    text = path.read_text(encoding="utf-8")
    return [(text, None)]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def iter_documents(data_dir: Path) -> Iterable[Path]:
    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def create_embeddings(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def build_index(
    data_dir: Path,
    index_path: Path,
    embedding_model: str = "text-embedding-3-small",
) -> int:
    client = get_client()
    records: list[dict] = []

    for file_path in iter_documents(data_dir):
        pages = read_document(file_path)
        for page_text, page_num in pages:
            chunks = chunk_text(page_text)
            if not chunks:
                continue

            embeddings = create_embeddings(client, chunks, embedding_model)
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                records.append(
                    {
                        "source": str(file_path.relative_to(data_dir)),
                        "text": chunk,
                        "embedding": embedding,
                        "page": page_num,
                    }
                )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return len(records)


def load_index(index_path: Path) -> list[Chunk]:
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    return [Chunk(**item) for item in payload]


def has_documents(data_dir: Path) -> bool:
    return any(iter_documents(data_dir))


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def retrieve(
    query: str,
    chunks: list[Chunk],
    embedding_model: str = "text-embedding-3-small",
    top_k: int = 4,
) -> list[Chunk]:
    client = get_client()
    query_embedding = create_embeddings(client, [query], embedding_model)[0]
    query_vector = np.array(query_embedding, dtype=np.float32)

    scored: list[tuple[float, Chunk]] = []
    for chunk in chunks:
        chunk_vector = np.array(chunk.embedding, dtype=np.float32)
        score = cosine_similarity(query_vector, chunk_vector)
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


def answer_question(
    question: str,
    chunks: list[Chunk],
    chat_model: str = "gpt-4o-mini",
    embedding_model: str = "text-embedding-3-small",
) -> tuple[str, list[Chunk]]:
    client = get_client()
    matches = retrieve(question, chunks, embedding_model=embedding_model)

    context = "\n\n".join(
        f"Source: {chunk.source}\nContent: {chunk.text}" for chunk in matches
    )
    system_prompt = (
        "You are a helpful RAG chatbot. Answer only from the provided context. "
        "If the answer is not in the context, say you do not know."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content, matches