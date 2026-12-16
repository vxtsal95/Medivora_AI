# Medivora AI

**Medical Knowledge Intelligence – RAG-Based Voice Assistant with Patient Digital Twin**

Technical assessment — Data Science & Generative AI Internship | Task 2 | Deliverable 15

## 1. Overview

Medivora AI is an educational medical information assistant combining retrieval-augmented generation (RAG), a private patient profile, experimental machine-learning risk classification, emergency screening and voice interaction. It is not a diagnostic, prescribing or clinically validated decision-support system. Use synthetic patient data only for the demonstration.

## 2. Technology stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, JavaScript |
| LLM | Groq API (configurable model) |
| Retrieval | ChromaDB, Sentence Transformers all-MiniLM-L6-v2 |
| Knowledge source | MedlinePlus |
| Patient storage | SQLite, bearer-token authentication |
| ML | scikit-learn, Logistic Regression, Gradient Boosting, TF-IDF triage |
| Speech-to-text | Browser SpeechRecognition / webkitSpeechRecognition |
| Text-to-speech | Piper TTS |
| Evaluation | pytest, pandas, matplotlib, jiwer |

## 3. Prerequisites

- Windows 10/11 with PowerShell (commands below target Windows).
- Python 3.11 recommended; a compatible Python version and dependency set are required.
- Internet access for Groq, medical ingestion, embedding model and Piper downloads.
- A valid Groq API key and an accessible chat model.
- Chrome or Edge with microphone permission for browser speech recognition; speakers for audio playback.
- Sufficient disk space for Python packages and downloaded models.

## 4. Project structure

```text
Medivora_AI/Medivora/
├── app/
│   ├── main.py          # FastAPI routes
│   ├── db.py            # SQLite storage
│   ├── schema.sql       # Database schema
│   ├── rag.py           # Retrieval and Groq generation
│   ├── safety.py        # Safety screening
│   ├── ingest.py        # Knowledge ingestion
│   ├── train.py         # Risk and triage training
│   └── evaluate.py      # Retrieval and transcript evaluation
├── data/                # Datasets, manifest and evaluation labels
├── chroma/              # Generated vector index
├── models/              # Trained ML and Piper artifacts
├── scripts/             # Additional evaluation utilities
├── static/index.html    # Dashboard
├── tests/test_core.py   # Existing unit tests
├── docs/                # Project documentation
├── results/             # Experiment outputs
├── requirements.txt
├── .env                 # Local configuration; never commit
└── README.md
```

## 5. Installation

Extract the project ZIP. Open PowerShell in the inner `Medivora` folder containing `requirements.txt` and `app/`.

```powershell
cd "<extracted-path>\Medivora_AI\Medivora"
py -3.11 -m venv .venv_clean
.\.venv_clean\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If activation is blocked, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry activation, or invoke `.\.venv_clean\Scripts\python.exe` directly. Do not reuse the archived virtual environment: it may contain machine-specific paths. Dependencies in the supplied requirements are not pinned; after successful validation, record the working versions using `python -m pip freeze > requirements-lock.txt`.

## 6. Environment configuration

Create or replace the local `.env` with the following settings. Obtain your own key from the [Groq console](https://console.groq.com/keys). Never publish a real key.

```dotenv
GROQ_API_KEY=replace_with_your_key
GROQ_MODEL=openai/gpt-oss-20b
PIPER_MODEL=models/en_US-lessac-medium.onnx
```

The model name is the default in the supplied RAG implementation; verify availability in your Groq account. Keep each assignment on a separate line. Rotate any credentials previously shared in a ZIP.

## 7. Build the medical knowledge base

```powershell
python -m app.ingest
python -c "from app.rag import collection; print('Chunks:', collection().count())"
python -m scripts.check_ingestion
```

Ingestion fetches 15 MedlinePlus topics, creates overlapping chunks, deduplicates by SHA-256, embeds them and stores source metadata. The first run downloads the embedding model. Inspect ingestion errors and confirm a nonzero collection count. The supplied archive lacks `chroma.sqlite3`; rebuild the index rather than relying on its incomplete vector files. If needed, stop the server and rename the old `chroma` directory before rebuilding. Live source changes may alter chunk counts.

## 8. Train the machine-learning models

```powershell
python -m app.train
Get-ChildItem models
```

Expected artifacts: `models/lr.joblib`, `models/gb.joblib`, `models/triage.joblib`, `results/risk.json`, `results/triage.json`, and `results/calibration.png`. Training uses the heart and triage datasets and writes new results; back up prior results before rerunning. Risk scores are experimental disease-classification outputs, not validated future-risk estimates.

## 9. Configure Piper TTS

The archive contains the voice configuration but not the ONNX voice weights. Download the matching model:

```powershell
python -m piper.download_voices en_US-lessac-medium --data-dir models
Get-ChildItem models/en_US-lessac-medium.onnx*
Get-Command piper
"Welcome to Medivora AI." | piper --model models/en_US-lessac-medium.onnx --output_file test.wav
Invoke-Item test.wav
```

Both `.onnx` and `.onnx.json` must be present. If the installed Piper version uses a different CLI, install a compatible version or adapt the subprocess invocation in `app/main.py`. Browser speech recognition is separate from Piper and may rely on a browser-provider online service.

## 10. Start the application

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Dashboard: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs
- OpenAPI schema: http://127.0.0.1:8000/openapi.json

SQLite initialization runs when the application imports. For development, optionally add `--reload`. Stop the server with Ctrl+C.

## 11. Demonstration workflow

1. Open the dashboard in Chrome or Edge.
2. Create a synthetic patient profile and retain the generated session token.
3. Ask an educational question, e.g. “What is diabetes?” Review the answer and citations.
4. Ask an emergency test question, e.g. “I have severe chest pain and difficulty breathing.” Verify urgent safety guidance rather than routine medical advice.
5. View experimental risk analysis and its limitations.
6. Allow microphone access, speak a question, review the transcript and submit it.
7. Use the audio playback feature to test Piper synthesis.
8. Verify that protected endpoints reject missing or invalid tokens.

## 12. API reference

| Method | Route | Authentication | Purpose |
|---|---|---|---|
| GET | `/` | No | Dashboard |
| POST | `/profile` | No | Create profile and return token |
| GET | `/profile` | Bearer | Read own profile |
| PUT | `/profile` | Bearer | Update own profile |
| POST | `/ask` | Bearer | Medical question and safety screening |
| GET | `/risk` | Bearer | Experimental risk classification |
| POST | `/speak` | Bearer | Generate WAV audio |
| GET | `/docs` | No | Swagger documentation |

Speech-to-text runs in the browser; there is no `/transcribe` endpoint in this version.

### PowerShell API smoke test

Keep the server running and open another PowerShell window:

```powershell
$base = 'http://127.0.0.1:8000'
$profile = @{age=45; sex=1; trestbps=120; chol=180; heart_rate=75; bmi=24.5; conditions=''; medications=''} | ConvertTo-Json
$session = Invoke-RestMethod -Uri "$base/profile" -Method Post -ContentType 'application/json' -Body $profile
$headers = @{Authorization="Bearer $($session.token)"}
Invoke-RestMethod -Uri "$base/profile" -Headers $headers
$question = @{question='What is diabetes?'; voice=$false} | ConvertTo-Json
Invoke-RestMethod -Uri "$base/ask" -Method Post -Headers $headers -ContentType 'application/json' -Body $question | ConvertTo-Json -Depth 10
Invoke-RestMethod -Uri "$base/risk" -Headers $headers
$emergency = @{question='I have severe chest pain and difficulty breathing'; voice=$false} | ConvertTo-Json
Invoke-RestMethod -Uri "$base/ask" -Method Post -Headers $headers -ContentType 'application/json' -Body $emergency | ConvertTo-Json -Depth 10
$speech = @{text='Welcome to Medivora AI.'} | ConvertTo-Json
Invoke-WebRequest -Uri "$base/speak" -Method Post -Headers $headers -ContentType 'application/json' -Body $speech -OutFile test.wav
Invoke-Item test.wav
```

For Swagger, create a profile first, then click **Authorize** and enter the returned token without the `Bearer` prefix.

## 13. Testing and experiment reproduction

From the project root with the environment activated:

```powershell
python -m pytest -v --tb=short
python -m scripts.check_ingestion
python -m app.evaluate
python -m scripts.evaluate_answers
```

The answer judge calls Groq and may consume quota. Review error counts and refusals, not only metrics on successful answers. Independently review `data/retrieval_labelled.csv`; retrospective labels do not establish independent retrieval accuracy.

For voice evaluation, speak the 12 reference questions in `data/voice_review.csv`, record actual transcripts and playback outcomes, and mark recorded rows `yes`. Then run:

```powershell
python -m scripts.voice_eval
```

| Output | Purpose |
|---|---|
| `results/ingestion_repeatability.json` | Ingestion repeatability |
| `results/retrieval.json` | Topic retrieval metrics |
| `results/risk.json` | Risk model comparison |
| `results/triage.json` | Triage evaluation |
| `results/answer_quality_summary.json` | Automated answer judge summary |
| `results/answer_quality_details.json` | Per-question outcomes |
| `results/voice_review.json` | Recorded voice WER and review |

## 14. Troubleshooting

| Problem | Resolution |
|---|---|
| ModuleNotFoundError | Activate the clean environment and install requirements; run from project root. |
| HTTP 401 from local API | Create a profile and send its token in Authorization: Bearer header. |
| Groq authentication/model error | Check local `.env`, key validity and model availability. |
| HTTP 429 from Groq | Respect rate limits and retry later; do not count failures as successful evaluations. |
| Empty retrieval | Rebuild ChromaDB and inspect ingestion logs. |
| Piper 503 | Verify voice weights, config, executable and compatible CLI. |
| Microphone unavailable | Use a supported browser, localhost and grant microphone permission. |
| Port 8000 in use | Stop the existing server or use another port and update the base URL. |
| dotenv parse warning | Correct malformed KEY=VALUE lines in `.env`. |

## 15. Security, limitations and submission

Use synthetic profiles only. The SQLite database and bearer tokens are local demo mechanisms, not a production medical privacy or authentication solution. Do not expose this server publicly. Groq and browser speech services may process submitted text or audio externally. Do not enter identifying medical information.

The supplied project still requires independent clinical answer review, larger triage testing, completed answer-judge and voice evaluations, and semantic cache validation. Existing results are not proof of clinical safety. Do not report incomplete experiments as passed.

Before submission, exclude `.env`, `.venv/`, `.venv_clean/`, `__pycache__/`, `.pytest_cache/`, private `patient.db`, and personal recordings. Supply an `.env.example` with placeholders, reproducible model-download instructions, verified results and documentation. Retain only redistributable data and artifacts.

**Documentation basis:** source files in the supplied Medivora_AI (2).zip. Commands are aligned with the inspected entry points; a fresh installation, live Groq calls and microphone/Piper playback have not been independently executed for this README.
