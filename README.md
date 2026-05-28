# AI-Powered Document Q&A (RAG Application)

A Retrieval-Augmented Generation (RAG) application built with LangChain, OpenAI, and ChromaDB that allows users to upload PDF documents and have a semantic chat conversations with the content.

## Tech Stack
- **Frontend:** Streamlit
- **Orchestration:** LangChain / LangChain-Classic
- **Vector DB:** ChromaDB
- **LLM / Embeddings:** OpenAI GPT-4o-mini & Text-Embedding-3-Small

## Setup Instructions
1. Clone the repo: `git clone <your-repo-url>`
2. Create venv: `python -m venv venv`
3. Activate venv: `.\venv\Scripts\Activate.ps1`
4. Install dependencies: `pip install -r requirements.txt`
5. Create a `.env` file with your `OPENAI_API_KEY`.
6. Run the app: `streamlit run app.py`
