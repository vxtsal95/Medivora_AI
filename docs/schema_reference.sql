CREATE TABLE IF NOT EXISTS patients(id INTEGER PRIMARY KEY, token TEXT UNIQUE NOT NULL, profile TEXT NOT NULL, version INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS conversations(id INTEGER PRIMARY KEY, patient_id INTEGER REFERENCES patients(id), question TEXT, response TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS cache(patient_id INTEGER REFERENCES patients(id), version INTEGER, revision TEXT, question TEXT, response TEXT, PRIMARY KEY(patient_id,version,revision,question));
CREATE TABLE IF NOT EXISTS audio_metadata(id INTEGER PRIMARY KEY, patient_id INTEGER REFERENCES patients(id), engine TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, url TEXT, title TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS evaluations(id INTEGER PRIMARY KEY, component TEXT, metrics TEXT);
