from pathlib import Path

from dotenv import load_dotenv

from rag_engine import build_index


def main() -> None:
    load_dotenv(dotenv_path=Path(__file__).parent / ".env")
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data"
    index_path = project_dir / "storage" / "index.json"

    if not data_dir.exists():
        raise SystemExit("Create a data folder and add .txt, .md, or .pdf files first.")

    count = build_index(data_dir=data_dir, index_path=index_path)
    print(f"Indexed {count} chunks into {index_path}")


if __name__ == "__main__":
    main()