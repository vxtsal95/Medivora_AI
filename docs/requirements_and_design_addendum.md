# Requirements and design addendum
Baseline: original Medivora ZIP; verify against current local code before submission.

## Requirements and acceptance
P0: authenticated profile CRUD; no cross-patient access; emergency screening before cache, retrieval or Groq; grounded educational answers with valid citations or refusal; microphone and Piper output; no diagnosis or prescription. Acceptance: two fictional profiles isolated, emergency route works with network unavailable, unsupported questions refused, empty input handled without server error.
P1: repeatable ingestion with stable IDs; two risk models and reproducible held-out metrics; 30 labelled questions; voice WER; cache isolation and threshold experiment; automated tests. P2: dashboard enhancements. All assessment deliverables remain required for submission even if lower priority during development.
Nonfunctional: protect API credentials; avoid real patient data; bounded network timeouts; report failures without exposing secrets; preserve provenance; record model versions and latency. Suggested targets (not clinical standards): zero observed leakage, emergency recall >=95% on independent test data, retrieval recall >=90%, WER <=15%. Report denominators and failures.
Assumptions: adult fictional profiles; English browser speech; network access for Groq and ingestion; Windows Python environment; local Piper model. Browser recognition is not guaranteed open source or offline; disclose assessment deviation. Groq receives prompt context; do not send real patient records. Risk models classify dataset disease presence, not future risk. No clinical validation.

## ER diagram (baseline)
```mermaid
erDiagram
 PATIENTS ||--o{ CONVERSATIONS : owns
 PATIENTS ||--o{ CACHE : owns
 PATIENTS ||--o{ AUDIO_METADATA : owns
 PATIENTS { int id PK
 string token UK
 string profile
 int version }
 CACHE { int patient_id FK
 int version
 string revision
 string question
 string response }
 CONVERSATIONS { int id PK
 int patient_id FK
 string question
 string response }
 AUDIO_METADATA { int id PK
 int patient_id FK
 string engine }
 DOCUMENTS { string id PK
 string url
 string title
 string updated }
 EVALUATIONS { int id PK
 string component
 string metrics }
```
Profile JSON holds conditions, medications and vitals. Cache composite key: patient ID, profile version, corpus/model revision, normalized question. Documents correspond to vector IDs. Evaluation table exists in baseline schema; population not verified. See design.md for architecture and DFD. Semantic reuse is disabled in baseline; do not claim it is implemented. Old cache rows should be purged under a retention policy. Production authentication, encryption and consent are deferred.

## Demo (live, 5 minutes)
1. Show architecture and ingestion count; rerun ingestion and compare vector IDs.
2. Create two fictional profiles; ask the same BP question and show isolation.
3. Ask a supported medical question and inspect cited passage; ask an unrelated question and show refusal.
4. Enter simulated severe chest pain; demonstrate emergency routing without Groq.
5. Speak a question, show transcript, play Piper output.
6. Show both risk models, calibration, subgroup limitation, retrieval and voice metrics, tests and known gaps. Never claim clinical validity.

AI assistance: ChatGPT assisted with code and documentation and retrospective annotations; candidate must review and understand all submitted work.
