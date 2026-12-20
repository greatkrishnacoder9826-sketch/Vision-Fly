# Vision-Fly X Paradox

<p align="center">
  <strong>Turn an idea into a video — with a team of AI agents.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python 3.11">
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/Orchestration-LangGraph-4F9D6E" alt="LangGraph">
  <img src="https://img.shields.io/badge/Status-Development-orange" alt="In development">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
</p>

Vision-Fly X Paradox is a multi-agent AI video-generation project. Give it a text prompt, an image, or a voice recording. Its agents turn that input into a script, review the script with safety checks, generate narration and scene visuals, and assemble the assets into a video.

> **Project status:** Under active development. Model/API availability, free-tier limits, and local hardware can affect generation.

---

## Contents

- [How it works](#how-it-works)
- [Features](#features)
- [Technology](#technology)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Environment variables](#environment-variables)
- [Run the application](#run-the-application)
- [API endpoints](#api-endpoints)
- [Privacy and API usage](#privacy-and-api-usage)
- [Known setup notes](#known-setup-notes)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## How it works

```text
                 TEXT / IMAGE / VOICE
                          |
                          v
                    INPUT AGENT
                          |
                          v
                    SCRIPT AGENT
                          |
                          v
                 GENERATED VIDEO SCRIPT
                          |
             +------------+------------+
             |            |            |
             v            v            v
          TOXICITY     COPYRIGHT     CULTURE
             |            |            |
             +------------+------------+
                          |
                          v
                    SAFETY REVIEW
                     /         \
                  PASS        REWRITE
                    \         /
                     APPROVED
                          |
                +---------+---------+
                |                   |
                v                   v
            VOICE AGENT         SCENE AGENT
                |                   |
                v                   v
          NARRATION AUDIO       IMAGE PROMPTS
                                    |
                                    v
                               IMAGE AGENT
                                    |
                                    v
                              GENERATED IMAGES
                +-------------------+
                |
                v
          VIDEO ASSEMBLER
                |
                v
          FINAL VIDEO (.mp4)
```

## Features

- **Multiple input modes:** Start with text, an image, or a voice recording.
- **AI script generation:** Convert an idea into a structured script with a hook, scenes, narration, and a call to action.
- **Safety review:** Run toxicity, copyright/IP, and cultural-sensitivity checks before continuing.
- **Narration generation:** Generate voice segments using Sarvam AI.
- **Scene planning:** Create scene prompts with a shared visual style for better consistency.
- **AI image generation:** Generate scene images through the Hugging Face Inference API, with configured model fallbacks.
- **Video assembly:** Combine generated images and narration into an MP4 video.
- **Local video library:** Keep completed video files in the configured local storage directory.
- **Background jobs:** Submit a generation job and check its progress through the API.

## Technology

| Area | Technology |
|---|---|
| Backend API | FastAPI, Uvicorn |
| Agent orchestration | LangGraph |
| LLM calls | Groq via LangChain |
| Image captioning | Hugging Face BLIP |
| Image generation | Hugging Face Inference API |
| Speech-to-text | Google Speech Recognition / faster-whisper (depending on configured path) |
| Text-to-speech | Sarvam AI |
| Video processing | MoviePy, FFmpeg |
| Frontend | HTML, CSS, JavaScript |

## Project structure

The backend currently expects the frontend assets inside a `static/` directory.

```text
Vision-Fly/
├── server.py
├── input_agent.py
├── script_agent_c.py
├── guardrails.py
├── voice_agent.py
├── scene_agent.py
├── image_agent.py
├── video_assembler.py
├── input_agent_api.py
├── frontend_request.js
├── requirements.txt
├── static/                 # required by server.py; move frontend files here
│   ├── index.html
│   ├── style.css
│   └── script.js
├── video_library/          # created automatically; generated videos
└── README.md
```

Some development notebooks are also included in the repository. The `video_library/` directory is created when the application runs; generated media should not be committed.

## Getting started

### Prerequisites

- Python 3.11 recommended
- Git
- API credentials for the providers used by the agents
- Internet access for external model/API requests

### 1. Clone the repository

```bash
git clone https://github.com/greatkrishnacoder9826-sketch/Vision-Fly.git
cd Vision-Fly
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current `requirements.txt` should be checked against the imports used by the agents before treating this as a complete installation. In particular, the codebase also imports LangGraph, LangChain's Groq integration, Sarvam AI, and other optional/model-specific packages. If installation reports a missing module, install the corresponding package and add it to `requirements.txt` so the setup remains reproducible.

### 4. Configure environment variables

Create a `.env` file in the project root. Add the credentials required by the providers you have configured:

```env
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_huggingface_token
SARVAM_API_KEY=your_sarvam_api_key

# Optional model/configuration overrides
GROQ_MODEL=openai/gpt-oss-120b
GUARDRAIL_MODEL=openai/gpt-oss-120b
SCENE_MODEL=openai/gpt-oss-120b
SARVAM_VOICE_ID=shubh
SARVAM_MODEL=bulbul:v3
```

Do not commit your `.env` file or expose API keys in screenshots, notebooks, logs, or source code. Keep `.env` in `.gitignore`.

### 5. Check the frontend folder

`server.py` loads the frontend from a directory named `static`. Make sure the repository contains:

```text
static/index.html
static/style.css
static/script.js
```

If those files are currently in the repository root, move them into a `static/` folder before starting the server, or update `server.py` to point to their actual location.

### 6. Start the server

```bash
uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

The interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/generate` | Submit a video-generation job |
| `GET` | `/api/status/{job_id}` | Check the status and progress of a job |
| `GET` | `/api/videos` | List generated videos |
| `GET` | `/health` | Check whether the API is responding |

The generation endpoint accepts multipart form data. Its input mode can be `text`, `image`, or `voice`. The backend also accepts options such as duration, language, tone, and aspect ratio.

## Privacy and API usage

Generated video files are stored locally by default in `video_library/`. However, this project uses external services for tasks such as LLM inference, speech generation, and image generation. Inputs sent to those providers may leave your machine and are subject to their respective privacy policies and terms.

Do not describe the application as fully offline or as keeping all input data on-device unless the external provider calls have been removed or replaced with local models.

## Known setup notes

- The backend expects a `static/` directory; confirm that the frontend files are placed there.
- Keep `requirements.txt` synchronized with the packages imported by the Python modules.
- Some model providers impose rate limits, queue times, or usage restrictions.
- Image and speech models may require additional downloads or system resources.
- The in-memory job queue is reset when the server restarts. Completed video files in local storage are separate from that job state.

## Roadmap

- [ ] Make dependency installation reproducible from `requirements.txt`.
- [ ] Add clearer setup validation for missing API keys and provider configuration.
- [ ] Improve job persistence so active job history can survive server restarts.
- [ ] Add configurable voice, language, narration speed, and style options.
- [ ] Add more transitions and background-audio controls.
- [ ] Add automated tests for agents and API endpoints.

## Contributing

Contributions, bug reports, and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`.
3. Commit your changes with a clear message.
4. Push the branch and open a Pull Request describing the change.

Please avoid committing API keys, generated media, virtual environments, or large model files.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Krishna** — [GitHub](https://github.com/greatkrishnacoder9826-sketch)
Co-authored-by: Krishna-Great <https://github.com/greatkrishnacoder9826-sketch>



Co-authored-by: Krishna-Great https://github.com/greatkrishnacoder9826-sketch
