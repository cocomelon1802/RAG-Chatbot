from pathlib import Path

from dotenv import load_dotenv

from rag_engine import answer_question, load_index


def main() -> None:
    load_dotenv(dotenv_path=Path(__file__).parent / ".env")
    project_dir = Path(__file__).parent
    index_path = project_dir / "storage" / "index.json"

    if not index_path.exists():
        raise SystemExit("Index not found. Run `python index_docs.py` first.")

    chunks = load_index(index_path)
    print("RAG chatbot is ready. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        answer, matches = answer_question(question, chunks)
        print(f"\nBot: {answer}\n")
        print("Sources:")
        for chunk in matches:
            print(f"- {chunk.source}")
        print()


if __name__ == "__main__":
    main()