# Requirements, assumptions and design
P0: evidence retrieval, citations/refusal, profile isolation, emergency priority, text/voice demo. P1: risk comparisons, evaluation, caching. P2: richer dashboard. Deal-breakers: cross-patient leakage and unsafe emergency routing. Target: zero leakage in tests, high triage recall on independent data, measurable retrieval and WER. No clinical claims. 20-hour allocation: requirements 2, data 2, architecture 2, implementation 7, experiments 3, testing 2, docs/demo 2.

## HLD / architecture
```mermaid
flowchart TD
 Browser --> FastAPI --> Auth --> Triage
 Triage -->|urgent| Guidance
 Triage -->|other| Cache --> Retrieval --> Groq --> Response
 SQLite --> Auth
 SQLite --> Cache
 Chroma --> Retrieval
 Response --> Piper
 SQLite --> RiskModels
```
## LLD
app.db: token hashing, profile CRUD and version. app.safety: regex and trained TF-IDF classifier. app.rag: embeddings, Chroma search, Groq JSON generation. app.train: split, fit, metrics and calibration. app.ingest: source extraction, overlapping chunks, SHA256 IDs and upsert. app.main: routes, safety-first orchestration, cache and TTS. SQLite schema in app/schema.sql; conditions, medications and vitals are embedded in profile JSON for MVP simplicity.
## DFD
```mermaid
flowchart LR
 User -->|profile| API --> SQLite
 User -->|question| API --> Safety
 Safety -->|nonurgent| Retrieval --> Chroma
 Sources --> Ingestion --> Chroma
 Retrieval -->|evidence| Groq --> API --> User
 API -->|text| Piper --> User
```
## Technology decisions
FastAPI provides typed APIs vs Streamlit; SQLite avoids server administration vs PostgreSQL; Chroma provides persistent vectors vs FAISS; MiniLM is small but not medical-specialized; Groq reduces local compute but adds network/privacy dependency vs local LLM; Piper local synthesis vs cloud TTS; Web Speech API simplifies microphone integration but is not guaranteed open source. Logistic regression is interpretable; gradient boosting captures nonlinearities but can overfit. UCI heart disease target is existing disease classification, not future risk. Only age, binary dataset sex, resting BP and cholesterol are used; BMI, pulse, conditions and medications are not model inputs. Dataset provenance and licensing: UCI Heart Disease dataset page; verify source license before redistribution. Dependencies and model licenses must be checked against installed versions. Risks: API outages, small biased datasets, false negatives, retrieval misses, browser support. Mitigation: fail closed, safety rules, independent evaluation, explicit uncertainty. No real patient data.
