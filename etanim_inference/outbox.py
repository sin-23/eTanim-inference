import json, logging
log = logging.getLogger(__name__)


class Outbox:
    """Every Firebase write and upload is a row, saved in the same transaction as the state change."""

    def __init__(self, store):
        self.store = store

    def enqueue(self, key, kind, payload, blob=None, collapse=False):
        with self.store.tx():
            if collapse:
                self.store.conn.execute("DELETE FROM outbox WHERE key=?", (key,))
            elif self.exists(key):
                return False
            self.store.conn.execute("INSERT INTO outbox(key,kind,payload,blob) VALUES(?,?,?,?)",
                                    (key, kind, json.dumps(payload), blob))
        return True

    def exists(self, key):
        return self.store.conn.execute("SELECT 1 FROM outbox WHERE key=?", (key,)).fetchone() is not None

    def rows(self):
        return [{"seq": r["seq"], "key": r["key"], "kind": r["kind"], "payload": json.loads(r["payload"]),
                 "blob": r["blob"]} for r in self.store.conn.execute("SELECT * FROM outbox ORDER BY seq")]


def _send(store, client, r):
    p = r["payload"]
    if r["kind"] == "update":
        client.update(p["paths"])
    elif r["kind"] == "upload":
        client.upload(p["path"], r["blob"])
        with store.tx():
            store.add_image(p["path"], len(r["blob"]), p["ts"])
    elif r["kind"] == "delete":
        client.delete(p["path"])
    elif r["kind"] == "delete_blob":
        client.delete_blob(p["path"])
        with store.tx():
            store.remove_image(p["path"])


def send_all(store, outbox, client):
    """Drain oldest first; failed rows are kept. A database failure stops the drain (offline).
    A Storage failure does not hold back database writes, only frame_request deletes."""
    upload_failures = 0
    storage_failed = False
    for r in outbox.rows():
        if (r["kind"] == "upload" and upload_failures >= 3) or (r["kind"] == "delete" and upload_failures):
            continue
        try:
            _send(store, client, r)
        except Exception as e:
            log.warning("send failed (%s): %s", r["key"], e)
            if r["kind"] not in ("upload", "delete_blob"):
                return False
            storage_failed = True
            upload_failures += r["kind"] == "upload"
            continue
        store.conn.execute("DELETE FROM outbox WHERE seq=?", (r["seq"],))
    return not storage_failed