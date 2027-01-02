import logging
from .config import CAP_REQ
from .uploader import crop_jpeg, frame_path

log = logging.getLogger(__name__)


def handle_requests(store, outbox, client, now_ms, load_frame):
    """On-demand snapshots (FR-28/29). Path and file come from the local entry, never from the request."""
    try:
        reqs = client.get_frame_requests()
    except Exception as e:
        log.warning("frame_requests read failed: %s", e)
        return
    for rid, r in (reqs or {}).items():
        r = r or {}
        delete = lambda: outbox.enqueue("reqdel:" + rid, "delete", {"path": "frame_requests/" + rid})
        e = store.find_entry(str(r.get("fruitId")), str(r.get("entryId")))
        if e is None:
            log.warning("request %s rejected: unknown entry", rid); delete(); continue
        path = frame_path(e["crop"], e["fruit_id"], e["entry_id"])
        if outbox.exists("upload:" + path):
            continue  # already queued; wait for the send
        if store.has_image(path):
            delete(); continue
        if store.cap_count("req", now_ms) >= CAP_REQ:
            log.warning("request %s rejected: daily cap", rid); delete(); continue
        frame = load_frame(e["archive_path"]) if e["archive_path"] else None
        if frame is None:
            log.warning("request %s rejected: archive file missing", rid); delete(); continue
        with store.tx():
            outbox.enqueue("upload:" + path, "upload", {"path": path, "ts": now_ms}, blob=crop_jpeg(frame, e["box"]))
            store.cap_inc("req", now_ms)
            delete()
    return bool(reqs)