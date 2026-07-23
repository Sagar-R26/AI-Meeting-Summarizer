# AI Meeting Summarizer with RAG

A fully local AI-powered meeting summarizer that transcribes audio, labels speakers, extracts decisions and action items, generates executive summaries, and lets you ask natural-language questions about past meetings — all running on your machine with no API keys or cloud services required.

## Project Preview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Meeting Summarizer                         │
├──────────────────┬──────────────────┬──────────────────────────────┤
│  ┌────────────┐  │  ┌────────────┐  │  ┌────────────────────────┐ │
│  │  Upload    │  │  │ Progress   │  │  │  Summary               │ │
│  │  Audio     │  │  │ [████]     │  │  │  Key decisions,        │ │
│  │  + Context │  │  │            │  │  │  action items, topics  │ │
│  └────────────┘  │  └────────────┘  │  └────────────────────────┘ │
│                  │                   │                             │
│  ┌────────────┐  │  ┌────────────┐  │  ┌────────────────────────┐ │
│  │  History   │  │  │  RAG Chat  │  │  │  Full Transcript      │ │
│  │  Browse &  │  │  │  Ask about │  │  │  Download .txt        │ │
│  │  Delete    │  │  │  meetings  │  │  │                       │ │
│  └────────────┘  │  └────────────┘  │  └────────────────────────┘ │
└──────────────────┴──────────────────┴──────────────────────────────┘
```

## Features

- **Audio Upload & Transcription** — Upload any audio/video file (mp3, mp4, wav, m4a, etc.); ffmpeg handles conversion; faster-whisper provides accurate local transcription
- **Language Detection** — Automatic language identification with confidence scoring; supports 12+ languages
- **Speaker Labeling** — Whisper segments are grouped into speaker turns for a readable dialogue transcript
- **Structured Extraction** — LLM extracts key topics, decisions, action items (with assignees), and open questions into structured JSON
- **Executive Summary** — Narrative 3–5 sentence summary generated from the extracted structure
- **Session History** — All meetings stored in SQLite with full details; browse, load, and delete past sessions
- **RAG Q&A** — Ask natural language questions about any meeting (or across all meetings); answers cite relevant transcript excerpts
- **Transcript Download** — Export the diarized transcript as a `.txt` file
- **Fully Local** — No cloud APIs, no data leaves your machine; faster-whisper + Ollama + ChromaDB all run locally
- **GPU Optional** — Runs on CPU with int8 quantisation; CUDA support when available

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                     User (Gradio Browser UI)                         │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────────────┐
│                         main.py (Entry Point)                        │
│  - Initialises SQLite DB     - Creates data directories              │
│  - Launches Gradio server    - Configures logging                    │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────────────┐
│                        ui/ (Gradio Frontend)                         │
│                                                                    │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────┐   │
│  │ Summarise Tab  │  │  History Tab   │  │  Chat (RAG) Tab    │   │
│  │ - Audio upload │  │ - Session list │  │ - Session selector │   │
│  │ - Progress     │  │ - Load detail  │  │ - Question input   │   │
│  │ - Results view │  │ - Delete       │  │ - Sources display  │   │
│  └───────┬────────┘  └───────┬────────┘  └─────────┬──────────┘   │
└──────────┼────────────────────┼─────────────────────┼──────────────┘
           │                    │                     │
┌──────────▼────────────────────▼─────────────────────▼──────────────┐
│                     pipeline/ (Core Processing)                     │
│                                                                    │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────┐   │
│  │ audio.py       │  │ transcriber.py │  │ summarizer.py      │   │
│  │ ffmpeg convert │──│ faster-whisper │──│ Ollama LLM         │   │
│  │ 16kHz mono WAV │  │ + lang detect │  │ extraction +       │   │
│  └────────────────┘  └────────────────┘  │ summary generation │   │
│                                          └─────────┬──────────┘   │
└────────────────────────────────────────────────────┼──────────────┘
                                                      │
┌─────────────────────────────────────────────────────▼──────────────┐
│               storage/ + rag/ (Persistence & RAG)                  │
│                                                                    │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────┐   │
│  │ SQLite DB      │  │ ChromaDB       │  │ Ollama Embeddings  │   │
│  │ - sessions     │  │ - per-session  │  │ - nomic-embed-text │   │
│  │ - action_items │  │   vector index │  │ - batch embedding  │   │
│  │ - chroma_refs  │  │ - cosine sim   │  └────────────────────┘   │
│  └────────────────┘  └────────────────┘                           │
└────────────────────────────────────────────────────────────────────┘
                               │
                    ┌──────────┼──────────┐
                    ▼          ▼          ▼
            ┌────────────┐ ┌────────┐ ┌──────────────┐
            │ faster-    │ │ Ollama │ │ ChromaDB     │
            │ whisper    │ │ Server │ │ Persistent   │
            │ (local)    │ │:11434  │ │ Client       │
            └────────────┘ └────────┘ └──────────────┘
```

### Data Flow

1. **Upload** → User uploads an audio/video file through the Gradio UI
2. **Convert** → ffmpeg converts the file to 16 kHz mono WAV
3. **Transcribe** → faster-whisper decodes the audio into text segments with word-level timestamps; language is auto-detected
4. **Label** → Whisper segments are grouped into alternating speaker turns (Speaker 1, Speaker 2, ...)
5. **Extract** → The diarized transcript is sent to Ollama (llama3.2) which returns structured JSON: decisions, action items, key topics, open questions
6. **Summarize** → The structured data is sent to Ollama again for a concise narrative summary
7. **Save** → All results are persisted to SQLite; the transcript file is saved for download
8. **Index** → Transcript chunks are embedded via Ollama (nomic-embed-text) and indexed in ChromaDB for RAG
9. **Query** → User asks a question → embedded → ChromaDB similarity search → retrieved chunks + question → Ollama generates a grounded answer

## Software Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Frontend | Gradio | Web UI framework |
| Transcription | faster-whisper (CTranslate2) | Local speech-to-text |
| LLM | Ollama (llama3.2) | Structured extraction, summary, RAG answers |
| Embeddings | Ollama (nomic-embed-text) | Text-to-vector for RAG |
| Vector Store | ChromaDB (cosine similarity) | Semantic search over transcripts |
| Session Store | SQLite (via sqlite3) | Meeting history persistence |
| Audio Processing | ffmpeg | Audio format conversion |
| Structured Data | Pydantic | Schema validation for LLM output |
| Configuration | python-dotenv + pydantic-settings | Environment-based config |

## Requirements

- **Python 3.10+**
- **Ollama** — Local LLM server ([install guide](https://ollama.ai/download))
- **ffmpeg** — Audio conversion ([install guide](https://ffmpeg.org/download.html))
- **4GB+ RAM** (8GB+ recommended)
- **GPU** optional — faster-whisper runs on CPU with int8 quantisation

### Python Dependencies

```
gradio>=5.0.0
faster-whisper>=1.0.0
chromadb>=1.5.0
httpx>=0.28.0
pydantic>=2.0.0
python-dotenv>=1.0.0
numpy>=1.24.0
```

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Sagar-R26/AI-Meeting-Summarizer.git
cd AI-Meeting-Summarizer
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install System Dependencies

**ffmpeg:**

| OS | Command |
|----|---------|
| Windows | Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH |
| Linux | `sudo apt install ffmpeg` |
| macOS | `brew install ffmpeg` |

**Ollama:**

| OS | Command |
|----|---------|
| Windows | Download from [ollama.ai/download](https://ollama.ai/download) |
| Linux | `curl -fsSL https://ollama.ai/install.sh \| sh` |
| macOS | `curl -fsSL https://ollama.ai/install.sh \| sh` |

### 4. Pull Ollama Models

```bash
# LLM for summarization and RAG answering
ollama pull llama3.2

# Embedding model for RAG vector search
ollama pull nomic-embed-text
```

### 5. Configure Environment

```bash
# Copy the example config
cp .env.example .env

# Edit .env if needed (defaults work for local setups)
```

Default `.env` values:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_LLM_MODEL` | `llama3.2` | Model for summarization + RAG |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Model for embeddings |
| `WHISPER_MODEL_SIZE` | `small` | tiny / base / small / medium / large-v3 |
| `WHISPER_DEVICE` | `cpu` | cpu / cuda / auto |
| `WHISPER_COMPUTE_TYPE` | `int8` | int8 / float16 / float32 |
| `DB_PATH` | `data/meetings.db` | SQLite database path |
| `CHROMA_PATH` | `data/chroma` | ChromaDB persistence directory |
| `TRANSCRIPT_DIR` | `data/transcripts` | Transcript output directory |
| `RAG_CHUNK_SIZE` | `500` | Characters per embedding chunk |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `RAG_TOP_K` | `4` | Number of chunks retrieved per query |

### 6. Run the Application

```bash
python main.py
```

Open **http://localhost:7860** in your browser.

> On first run, faster-whisper downloads the selected model size (e.g., `small` = ~460 MB). Subsequent runs use the cached model.

## Usage

### Summarise Tab

1. Upload an audio or video file (mp3, mp4, wav, m4a, etc.)
2. Optionally provide context (e.g., "Q3 budget review with engineering")
3. Click **Process meeting**
4. Results appear across five sub-tabs: Summary, Decisions, Action items, Open questions, Full transcript
5. Download the transcript as `.txt`

### History Tab

- Browse all past sessions (newest first)
- Paste a session ID to load full details
- Re-download any session's transcript
- Delete sessions (also removes the ChromaDB vector index)

### Chat (RAG) Tab

- Select a specific session or search across all meetings
- Ask natural language questions (e.g., "What was decided about the deadline?")
- Source excerpts used to generate the answer are shown below it

## Configuration

All settings are controlled via environment variables in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server base URL |
| `OLLAMA_LLM_MODEL` | `llama3.2` | Model for summarisation and RAG |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Model for embeddings |
| `WHISPER_MODEL_SIZE` | `small` | Whisper model: tiny / base / small / medium / large-v3 |
| `WHISPER_DEVICE` | `cpu` | Inference device: cpu / cuda / auto |
| `WHISPER_COMPUTE_TYPE` | `int8` | Quantisation: int8 / float16 / float32 |
| `APP_HOST` | `0.0.0.0` | Gradio server bind address |
| `APP_PORT` | `7860` | Gradio server port |
| `DEBUG` | `false` | Enable verbose logging |
| `DB_PATH` | `data/meetings.db` | SQLite database file |
| `CHROMA_PATH` | `data/chroma` | ChromaDB persistence directory |
| `TRANSCRIPT_DIR` | `data/transcripts` | Transcript file output directory |
| `RAG_CHUNK_SIZE` | `500` | Characters per transcript chunk for embedding |
| `RAG_CHUNK_OVERLAP` | `50` | Character overlap between consecutive chunks |
| `RAG_TOP_K` | `4` | Number of most-similar chunks retrieved per query |

## Project Structure

```
ai-meeting-summarizer/
├── main.py               # Entry point — initialises DB, launches UI
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
├── .gitignore
├── core/
│   ├── config.py         # Settings from environment / .env
│   ├── exceptions.py     # Custom exception hierarchy
│   └── logger.py         # Logging configuration
├── pipeline/
│   ├── audio.py          # ffmpeg audio preprocessing
│   ├── transcriber.py    # faster-whisper transcription + language detection
│   ├── summarizer.py     # Ollama LLM — extraction + summary generation
│   └── output_parser.py  # Pydantic models and JSON parsing for LLM output
├── storage/
│   ├── db.py             # SQLite initialisation and connection
│   └── session_repo.py   # Session CRUD operations
├── rag/
│   ├── embedder.py       # Ollama embedding generation
│   ├── vector_store.py   # ChromaDB collection management
│   ├── retriever.py      # Chunking, index building, retrieval
│   └── rag_chain.py      # RAG Q&A — retrieve + prompt + answer
└── ui/
    ├── app.py            # Gradio Blocks application
    ├── components.py     # Reusable UI component factories
    ├── summarise_tab.py  # Upload, process, display results
    ├── history_tab.py    # Browse, load, delete past sessions
    └── chat_tab.py       # RAG-based question answering
```

## Acknowledgements

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — CTranslate2-based Whisper inference
- [Ollama](https://ollama.com) — Local LLM inference server
- [ChromaDB](https://www.trychroma.com) — Open-source vector database
- [Gradio](https://www.gradio.app) — Machine learning web UI framework
- [ffmpeg](https://ffmpeg.org) — Multimedia processing library

## Author

**Sagar R**
- GitHub: https://github.com/Sagar-R26
- Project: AI Meeting Summarizer
