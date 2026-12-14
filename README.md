# AI Engineering: RAG Systems & Agentic AI

A hands-on repository covering Python basics (`python101/`), deterministic retrieval & evaluation (**Phase 1: `rag/`**), and stateful multi-step workflows (**Phase 2: `agentic_ai/`**).

See [ROADMAP.md](ROADMAP.md) for the full 8-week curriculum and weekly milestones.

---

## Repository Structure

```text
/
├── README.md                    # Setup + how to use all resources
├── ROADMAP.md                   # Full 8-week AI Engineering roadmap
├── .env.example                 # Template for your Groq API key & model names
├── .gitignore                   # Ignores .env, .venv/, .cache/, __pycache__/
│
├── python101/                   # Bite-sized Python basics (start here if new to Python!)
│   ├── 01_loop.py ... 10_mini_rag_preview.py
│   └── helper.py
│
├── rag/
│   ├── index.html               # Local interactive viewer for theory + code
│   ├── requirements.txt         # Phase 1 Python dependencies
│   ├── RAG_System_Devbits.pdf   # Printable curriculum overview PDF
│   ├── resources.txt            # Curated videos & external reading links
│   ├── theory/                  # Topic markdown notes (01_... to 12_...)
│   ├── code/                    # Runnable step-by-step demos (common.py + topic_01..12/)
│   └── project_01/              # Phase 1 Capstone: GitHub Repository Q&A System
│
└── agentic_ai/                  # Phase 2 placeholder (LangGraph & Agentic AI)
```

---

## Setup (Do These Steps in Order)

### 1. Fork (and Star) the Repository
1. Go to [github.com/Sparsh-Rastogi/Devbits_26-27](https://github.com/Sparsh-Rastogi/Devbits_26-27).
2. Click **Fork** (top-right) to create your own copy under your GitHub account. Feel free to leave a **Star** too!

### 2. Set Up Git and Clone Your Fork Locally
> **Important:** Make sure Git is installed and configured on your laptop *before* cloning.

1. Check if Git is installed (and configure your name/email once if you haven't already):

   ```bash
   git --version
   git config --global user.name "Your Name"
   git config --global user.email "your-email@example.com"
   ```

   *(If `git` is not recognized or you haven't set up Git & GitHub yet, download Git from [git-scm.com](https://git-scm.com/downloads) and watch [this Git & GitHub setup video](https://youtu.be/Ez8F0nW6S-w?si=ErZBlfF9VKT9ljtJ), then restart your terminal.)*

2. Clone **your fork** (replace `<your-username>` with your GitHub username) and enter the folder:

   ```bash
   git clone https://github.com/<your-username>/Devbits_26-27.git
   cd Devbits_26-27
   ```

### 3. Create and Activate a Virtual Environment
A virtual environment (`.venv`) keeps this project's Python packages isolated from the rest of your system. Make sure Python 3.10+ is installed (`py --version` on Windows, `python3 --version` on macOS/Linux).

**Windows:**

```powershell
py -m venv .venv

# PowerShell:
.venv\Scripts\Activate.ps1

# Command Prompt (cmd.exe):
.venv\Scripts\activate.bat
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then re-run `.venv\Scripts\Activate.ps1`.)*

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Once activated, you should see `(.venv)` at the start of your terminal prompt. Remember to activate `.venv` every time you open a new terminal to work on this repo.

### 4. Install Dependencies
With `.venv` active, install the Phase 1 packages:

```bash
pip install -r rag/requirements.txt
```

> Embeddings and cross-encoder rerankers run locally on your machine via `sentence-transformers`, so you don't need any extra paid APIs for them.

### 5. Get Your Groq API Key and Add It to `.env`
1. Sign up / log in at [console.groq.com/home](https://console.groq.com/home) (free tier, no credit card required) and create an API key.
2. Copy `.env.example` into a new `.env` file in the repository root:

   ```powershell
   # Windows PowerShell
   Copy-Item .env.example .env
   ```

   ```bash
   # macOS / Linux / Git Bash
   cp .env.example .env
   ```

3. Open `.env` and replace `your_key_here` with your actual key:

   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   GROQ_MODEL_FAST=qwen/qwen3.8-27b           # classification, judging, scoring
   GROQ_MODEL_SMART=openai/gpt-oss-120b        # answer generation
   ```

   *(Never share or commit `.env` — it is already listed in `.gitignore`.)*

---

## How to Use the Resources

### Step A: New to Python? Start with `python101/`
If you're coming from C/C++ or haven't read much Python before, go through `python101/` in order (`01_loop.py` → `10_mini_rag_preview.py`). Each file is short, playful, and needs **no API key**:

```bash
python python101/01_loop.py
```

By the time `10_mini_rag_preview.py` makes sense to you, you'll be able to read every script in `rag/code/` comfortably.

### Step B: Read the Theory & Curated Links
You have three ways to study the concepts for Topics 1–12:
1. **Interactive Topic Viewer (`rag/index.html`):**
   Browsers block `fetch()` over `file://`, so serve `rag/` over a local HTTP server from a terminal:

   ```bash
   cd rag
   python -m http.server 8000
   ```

   Then open [http://localhost:8000](http://localhost:8000) in your browser to browse the *Theory* and *Code* tabs side-by-side. *(Press `Ctrl+C` in the terminal to stop the server when done.)*
2. **Markdown & PDF Notes:** Read `rag/theory/01_prompt_engineering.md` – `12_eval_runner.md` directly, or check [rag/RAG_System_Devbits.pdf](rag/RAG_System_Devbits.pdf).
3. **External Videos & Guides:** Check [rag/resources.txt](rag/resources.txt) for extra conceptual videos and reading links.

### Step C: Run & Experiment with the Topic Demos (`rag/code/`)
Always run demo scripts from the **repository root** with `.venv` active. For example, Topic 1 Step 1:

```bash
python rag/code/topic_01/01_first_call.py
```

Recommended learning loop for every topic (`topic_01` through `topic_12`):
1. Read the topic's theory notes first (~20–30 min).
2. Run each script in `rag/code/topic_NN/` as-is (`01_...`, `02_...`, `03_...`).
3. Tweak the constants at the top of the file (or CLI flags — many scripts support `--help`), **predict what will change**, and re-run to observe token counts, latency, and output differences.

> **Tip on free-tier limits:** Most scripts use `rag/code/common.py`, which automatically retries on rate limits and caches LLM responses in `.cache/` so re-running a script doesn't waste your Groq quota.

### Step D: Projects & Next Phase
- **Phase 1 Capstone (`rag/project_01/`):** Build a GitHub Repository Q&A System combining ingestion, code-aware chunking, hybrid retrieval, citations, and evaluation.
- **Phase 2 (`agentic_ai/`):** Stateful multi-step agents with LangGraph (coming next — see [ROADMAP.md](ROADMAP.md) for the preview).
