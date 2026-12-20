"""群内统计和模式。只记录汇总计数，不保存群图、昵称、消息或识别理由。"""
import hashlib
import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from threading import Lock


class Records:
    def __init__(self, path: Path):
        self.path = path
        self.lock = Lock()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value BLOB);
                CREATE TABLE IF NOT EXISTS modes (room TEXT PRIMARY KEY, mode TEXT);
                CREATE TABLE IF NOT EXISTS daily (
                    room TEXT, day TEXT, checked INTEGER, hits INTEGER, cached INTEGER,
                    PRIMARY KEY(room,day));
                CREATE TABLE IF NOT EXISTS counts (
                    room TEXT, user TEXT, character TEXT, hits INTEGER,
                    PRIMARY KEY(room,user,character));
            """)
            db.execute("INSERT OR IGNORE INTO settings VALUES('salt',?)", (os.urandom(32),))
            self.salt = db.execute("SELECT value FROM settings WHERE name='salt'").fetchone()[0]
            return dict(db.execute("SELECT room,mode FROM modes"))

    def key(self, *parts):
        return hashlib.blake2b(repr(parts).encode(), key=self.salt, digest_size=16).hexdigest()

    def set_mode(self, room, mode):
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO modes VALUES (?,?)", (self.key(room), mode))

    def record(self, room, user, character, cached):
        group = self.key(room)
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                INSERT INTO daily VALUES (?,?,1,?,?)
                ON CONFLICT(room,day) DO UPDATE SET checked=checked+1,
                    hits=hits+excluded.hits, cached=cached+excluded.cached
            """, (group, date.today().isoformat(), int(bool(character)), int(cached)))
            if character:
                db.execute("""
                    INSERT INTO counts VALUES (?,?,?,1)
                    ON CONFLICT(room,user,character) DO UPDATE SET hits=hits+1
                """, (group, self.key(room, user), character))

    def today(self, room):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(
                "SELECT checked,hits,cached FROM daily WHERE room=? AND day=?",
                (self.key(room), date.today().isoformat()),
            ).fetchone() or (0, 0, 0)

    def ranks(self, room, user=None):
        params = [self.key(room)]
        query = "SELECT character,SUM(hits) AS total FROM counts WHERE room=?"
        if user is not None:
            query += " AND user=?"
            params.append(self.key(room, user))
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(query + " GROUP BY character ORDER BY total DESC,character", params).fetchall()
