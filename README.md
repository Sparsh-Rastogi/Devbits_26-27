# AI Engineering: RAG Systems & Agentic AI

A hands-on repository covering deterministic retrieval & evaluation (**Phase 1: `rag/`**) and stateful multi-step workflows (**Phase 2: `agentic_ai/`**).

## Structure

```text
/
├── README.md
├── .env.example
├── .gitignore
├── rag/
│   ├── index.html          # Local theory + code viewer
│   ├── requirements.txt    # Phase 1 Python dependencies
│   ├── theory/             # Topic markdown notes (NN_name.md)
│   ├── code/               # Runnable demos (common.py + NN_name.py)
│   └── project_01/         # Phase 1 Capstone: GitHub Repository Q&A System
└── agentic_ai/             # Phase 2 placeholder (LangGraph & Agentic AI)
```

## Setup

1. **Create and activate a virtual environment (Windows)**

   ```powershell
   py -m venv .venv
   # PowerShell
   .venv\Scripts\Activate.ps1
   # Command Prompt (cmd.exe)
   .venv\Scripts\activate.bat
   ```

   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)*

2. **Install Phase 1 dependencies**

   ```bash
   pip install -r rag/requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and add your free-tier API key from [console.groq.com](https://console.groq.com):

   ```bash
   cp .env.example .env
   ```

   Embeddings and cross-encoder reranking run locally via `sentence-transformers` (no extra API keys needed).

## How to Run

### Topic Viewer (`rag/index.html`)

Browsers block `fetch()` over `file://`, so serve `rag/` over HTTP:

```bash
cd rag
python -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

### Topic Demos (`rag/code/`)

Run any topic script directly from the repository root (for example, Topic 1 Step 1):

```bash
python rag/code/topic_01/01_first_call.py
```
