import json, sqlite3
from contextlib import contextmanager
from .config import PREFIX
from .timeutil import garden_date

SCHEMA = """
CREATE TABLE IF NOT EXISTS counters(crop TEXT PRIMARY KEY, n INTEGER);
CREATE TABLE IF NOT EXISTS candidates(id INTEGER PRIMARY KEY AUTOINCREMENT, camera TEXT, crop TEXT, stage TEXT,
  confidence REAL, box TEXT, first_ms INTEGER, last_ms INTEGER, hist TEXT, unseen INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS fruits(id TEXT PRIMARY KEY, crop TEXT, camera TEXT, stage TEXT, confidence REAL, box TEXT,
  first_seen INTEGER, last_seen INTEGER, closed INTEGER DEFAULT 0, pending_stage TEXT, pending_hist TEXT DEFAULT '[]',
  ripe_first_ms INTEGER, reminder_sent INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS entries(fruit_id TEXT, entry_id TEXT, crop TEXT, stage TEXT, confidence REAL, ts INTEGER,
  frame_path TEXT, archive_path TEXT, box TEXT, PRIMARY KEY(fruit_id, entry_id));
CREATE TABLE IF NOT EXISTS caps(day TEXT, kind TEXT, n INTEGER, PRIMARY KEY(day, kind));
CREATE TABLE IF NOT EXISTS images(path TEXT PRIMARY KEY, size INTEGER, ts INTEGER, deleting INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS harvest_cache(fruit_id TEXT PRIMARY KEY, harvested_at INTEGER);
CREATE TABLE IF NOT EXISTS harvest_checks(fruit_id TEXT, harvested_at INTEGER, PRIMARY KEY(fruit_id, harvested_at));
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS outbox(seq INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT, kind TEXT, payload TEXT, blob BLOB);
"""


def _row(r):
    if r is None:
        return None
    d = dict(r)
    for k in ("box",):
        if k in d and d[k] is not None:
            d[k] = tuple(json.loads(d[k]))
    for k in ("hist", "pending_hist"):
        if k in d and d[k] is not None:
            d[k] = json.loads(d[k])
    return d


class Store:
    """One SQLite file (WAL, full sync). tx() groups a state change with its outbox rows."""

    def __init__(self, path):
        self.conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.executescript(SCHEMA)
        self._depth = 0

    @contextmanager
    def tx(self):
        if self._depth:
            yield
            return
        self.conn.execute("BEGIN IMMEDIATE")
        self._depth = 1
        try:
            yield
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        finally:
            self._depth = 0

    def _q(self, sql, *a):
        return self.conn.execute(sql, a)

    # ids and meta
    def next_id(self, crop):
        self._q("INSERT OR IGNORE INTO counters VALUES(?,0)", crop)
        self._q("UPDATE counters SET n=n+1 WHERE crop=?", crop)
        n = self._q("SELECT n FROM counters WHERE crop=?", crop).fetchone()[0]
        return "%s-%04d" % (PREFIX[crop], n)

    def meta(self, k, default=None):
        r = self._q("SELECT v FROM meta WHERE k=?", k).fetchone()
        return r[0] if r else default

    def set_meta(self, k, v):
        self._q("INSERT OR REPLACE INTO meta VALUES(?,?)", k, v)

    # candidates
    def add_candidate(self, camera, crop, g, ms):
        self._q("INSERT INTO candidates(camera,crop,stage,confidence,box,first_ms,last_ms,hist) VALUES(?,?,?,?,?,?,?,?)",
                camera, crop, g.stage, g.confidence, json.dumps(g.box), ms, ms, "[1]")

    def candidates(self, camera=None):
        q = "SELECT * FROM candidates" + (" WHERE camera=?" if camera is not None else "") + " ORDER BY id"
        return [_row(r) for r in self._q(q, *([camera] if camera is not None else []))]

    def update_candidate(self, cid, **kw):
        for k in ("box", "hist"):
            if k in kw:
                kw[k] = json.dumps(list(kw[k]))
        self._q("UPDATE candidates SET %s WHERE id=?" % ",".join(k + "=?" for k in kw), *kw.values(), cid)

    def delete_candidate(self, cid):
        self._q("DELETE FROM candidates WHERE id=?", cid)

    # fruits
    def add_fruit(self, fid, crop, camera, stage, conf, box, first_seen, last_seen):
        self._q("INSERT INTO fruits(id,crop,camera,stage,confidence,box,first_seen,last_seen) VALUES(?,?,?,?,?,?,?,?)",
                fid, crop, camera, stage, conf, json.dumps(box), first_seen, last_seen)

    def fruit(self, fid):
        return _row(self._q("SELECT * FROM fruits WHERE id=?", fid).fetchone())

    def fruits(self, camera=None):
        q = "SELECT * FROM fruits" + (" WHERE camera=?" if camera is not None else "") + " ORDER BY id"
        return [_row(r) for r in self._q(q, *([camera] if camera is not None else []))]

    def update_fruit(self, fid, **kw):
        for k in ("box", "pending_hist"):
            if k in kw:
                kw[k] = json.dumps(list(kw[k]))
        self._q("UPDATE fruits SET %s WHERE id=?" % ",".join(k + "=?" for k in kw), *kw.values(), fid)

    # entries
    def add_entry(self, fid, eid, crop, stage, conf, ts, frame_path, archive_path, box):
        self._q("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)", fid, eid, crop, stage, conf, ts, frame_path,
                archive_path, json.dumps(box))

    def entries(self, fid):
        return [_row(r) for r in self._q("SELECT * FROM entries WHERE fruit_id=? ORDER BY ts, entry_id", fid)]

    def find_entry(self, fid, eid):
        return _row(self._q("SELECT * FROM entries WHERE fruit_id=? AND entry_id=?", fid, eid).fetchone())

    # daily caps
    def cap_count(self, kind, ms):
        r = self._q("SELECT n FROM caps WHERE day=? AND kind=?", garden_date(ms), kind).fetchone()
        return r[0] if r else 0

    def cap_inc(self, kind, ms):
        self._q("INSERT OR IGNORE INTO caps VALUES(?,?,0)", garden_date(ms), kind)
        self._q("UPDATE caps SET n=n+1 WHERE day=? AND kind=?", garden_date(ms), kind)

    # bucket images
    def add_image(self, path, size, ts):
        self._q("INSERT OR IGNORE INTO images(path,size,ts) VALUES(?,?,?)", path, size, ts)

    def has_image(self, path):
        return self._q("SELECT 1 FROM images WHERE path=?", path).fetchone() is not None

    def bucket_bytes(self):
        return self._q("SELECT COALESCE(SUM(size),0) FROM images WHERE deleting=0").fetchone()[0]

    def oldest_images(self):
        return [dict(r) for r in self._q("SELECT * FROM images WHERE deleting=0 ORDER BY ts, path")]

    def mark_deleting(self, path):
        self._q("UPDATE images SET deleting=1 WHERE path=?", path)

    def remove_image(self, path):
        self._q("DELETE FROM images WHERE path=?", path)

    # harvest
    def set_harvested(self, pairs):
        self._q("DELETE FROM harvest_cache")
        for fid, at in pairs:
            self._q("INSERT OR REPLACE INTO harvest_cache VALUES(?,?)", fid, at)

    def harvested_ids(self):
        return {r[0] for r in self._q("SELECT fruit_id FROM harvest_cache")}

    def has_check(self, fid, at):
        return self._q("SELECT 1 FROM harvest_checks WHERE fruit_id=? AND harvested_at=?", fid, at).fetchone() is not None

    def add_check(self, fid, at):
        self._q("INSERT OR IGNORE INTO harvest_checks VALUES(?,?)", fid, at)
