import sqlite3, json, hashlib, os, hmac
from pathlib import Path
import pandas as pd
DB_PATH=Path(__file__).with_name("cardiodetect.db")

def _connect():
    return sqlite3.connect(DB_PATH)

def init_db():
    with _connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, salt TEXT NOT NULL, password_hash TEXT NOT NULL)")
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            model TEXT, prediction INTEGER, probability REAL, inputs TEXT)""")

def _hash(password,salt):
    return hashlib.pbkdf2_hmac("sha256",password.encode(),bytes.fromhex(salt),180000).hex()

def register_user(username,password):
    salt=os.urandom(16).hex()
    try:
        with _connect() as con: con.execute("INSERT INTO users VALUES (?,?,?)",(username,salt,_hash(password,salt)))
        return True
    except sqlite3.IntegrityError: return False

def verify_user(username,password):
    with _connect() as con:
        row=con.execute("SELECT salt,password_hash FROM users WHERE username=?",(username,)).fetchone()
    return bool(row and hmac.compare_digest(_hash(password, row[0]), row[1]))

def save_prediction(username,model,prediction,probability,inputs):
    with _connect() as con:
        con.execute("INSERT INTO predictions(username,model,prediction,probability,inputs) VALUES (?,?,?,?,?)",
                    (username,model,prediction,probability,json.dumps(inputs,default=str)))

def get_history(username):
    with _connect() as con:
        rows=con.execute("SELECT created_at,model,prediction,probability,inputs FROM predictions WHERE username=? ORDER BY id DESC",(username,)).fetchall()
    return pd.DataFrame(rows,columns=["Date","Model","Prediction (0/1)","Positive probability","Input parameters"])
