import sqlite3, secrets, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def connect():
    c=sqlite3.connect(ROOT/'patient.db'); c.row_factory=sqlite3.Row; c.execute('PRAGMA foreign_keys=ON'); return c
def init():
    with connect() as c: c.executescript((ROOT/'app/schema.sql').read_text())
def digest(token): return hashlib.sha256(token.encode()).hexdigest()
def create(profile):
    token=secrets.token_urlsafe(32)
    with connect() as c: c.execute('INSERT INTO patients(token,profile) VALUES (?,?)',(digest(token),json.dumps(profile)))
    return token
def get(token):
    with connect() as c: return c.execute('SELECT * FROM patients WHERE token=?',(digest(token),)).fetchone()
def update(token,profile):
    with connect() as c: c.execute('UPDATE patients SET profile=?,version=version+1 WHERE token=?',(json.dumps(profile),digest(token)))
