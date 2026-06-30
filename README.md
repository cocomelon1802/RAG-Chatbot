# Minimal RAG Chatbot

This project is a simple Retrieval-Augmented Generation (RAG) chatbot in Python.

## What it does

1. Reads `.txt`, `.md`, and `.pdf` files from the `data/` folder
2. Splits documents into chunks
3. Creates embeddings for those chunks
4. Saves the chunk text and embeddings to `storage/index.json`
5. Retrieves the most relevant chunks for each question
6. Sends the question plus retrieved context to the model for the final answer

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Add documents

Create a `data/` folder in the project root and place your `.txt`, `.md`, or `.pdf` files inside it.

## Build the index

```bash
python index_docs.py
```

## Start chatting in the terminal

```bash
python chat.py
```

## Start the Streamlit UI

```bash
streamlit run streamlit_app.py
```

The app lets you:

- see whether documents and the index are available
- build or refresh the index from the sidebar
- chat with your indexed files in a browser UI
- inspect the retrieved source files for each answer

## Project structure

```text
rag-project/
|-- chat.py
|-- index_docs.py
|-- rag_engine.py
|-- requirements.txt
|-- .env.example
|-- data/
`-- storage/
```

## Notes

- This is a beginner-friendly starter project.
- It uses a JSON file as a lightweight local index instead of a full vector database.
- If you want, the next step can be upgrading this to FastAPI, Streamlit, LangChain, or a real vector database.