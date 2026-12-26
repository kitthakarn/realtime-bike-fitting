"""บันทึกบัญชีในเครื่องและสรุปเซสชันลง SQLite (ไม่เก็บภาพหรือวิดีโอ)"""
import hashlib
import hmac
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

FIELDS = ("duration_s", "mode", "side", "source", "model", "cycles", "knee_extension",
          "knee_flexion", "elbow", "shoulder", "torso", "confidence", "valid")
ROUNDS = 200_000


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ROUNDS)


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL,"
                       " salt BLOB NOT NULL, hash BLOB NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY,"
                       " user_id INTEGER NOT NULL REFERENCES users(id), started_at TEXT NOT NULL, "
                       + ", ".join(FIELDS) + ")")

    def _db(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return _Transaction(db)

    def register(self, name, password):
        """คืน id ของบัญชีใหม่ ถ้าข้อมูลใช้ไม่ได้จะ raise ValueError พร้อมข้อความให้ผู้ใช้"""
        if not isinstance(name, str) or not 3 <= len(name.strip()) <= 32:
            raise ValueError("ชื่อผู้ใช้ต้องยาว 3-32 ตัวอักษร")
        if not isinstance(password, str) or len(password) < 8:
            raise ValueError("รหัสผ่านต้องยาวอย่างน้อย 8 ตัวอักษร")
        salt = os.urandom(16)
        try:
            with self._db() as db:
                return db.execute("INSERT INTO users(name, salt, hash) VALUES(?, ?, ?)",
                                  (name.strip(), salt, _hash(password, salt))).lastrowid
        except sqlite3.IntegrityError:
            raise ValueError("มีชื่อผู้ใช้นี้แล้ว") from None

    def login(self, name, password):
        """คืน id ของบัญชี หรือ None"""
        if not isinstance(name, str) or not isinstance(password, str):
            return None
        with self._db() as db:
            row = db.execute("SELECT * FROM users WHERE name = ?", (name.strip(),)).fetchone()
        if row and hmac.compare_digest(row["hash"], _hash(password, row["salt"])):
            return row["id"]
        return None

    def save(self, user_id, summary, started_at=None):
        started_at = started_at or f"{datetime.now():%Y-%m-%d %H:%M}"
        with self._db() as db:
            return db.execute(
                f"INSERT INTO sessions(user_id, started_at, {', '.join(FIELDS)}) "
                f"VALUES({', '.join('?' * (len(FIELDS) + 2))})",
                (user_id, started_at, *(summary[f] for f in FIELDS))).lastrowid

    def sessions(self, user_id):
        with self._db() as db:
            rows = db.execute("SELECT * FROM sessions WHERE user_id = ? ORDER BY id DESC", (user_id,))
            return [dict(r) for r in rows]


class _Transaction:
    """commit เมื่อสำเร็จ และปิดการเชื่อมต่อทุกครั้ง (sqlite3 เองไม่ปิดให้)"""

    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, kind, *exc):
        with closing(self.db):
            self.db.rollback() if kind else self.db.commit()
