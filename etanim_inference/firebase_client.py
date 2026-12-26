"""Admin SDK wrapper. Every path is under systems/{systemId}/. Not unit-tested: needs a real project."""
from .config import CROPS


class OfflineClient:
    """Used when Firebase cannot be set up at start (FR-3): every call fails, rows stay queued."""

    def __getattr__(self, name):
        def fail(*a, **k):
            raise ConnectionError("Firebase unavailable")
        return fail


class FirebaseClient:
    def __init__(self, system_id, key_path, db_url, bucket):
        import firebase_admin
        from firebase_admin import credentials, db, storage
        app = firebase_admin.initialize_app(credentials.Certificate(key_path),
                                            {"databaseURL": db_url, "storageBucket": bucket})
        self._db, self._bucket = db, storage.bucket(app=app)
        self.root = "systems/" + system_id

    def _ref(self, path=""):
        return self._db.reference(self.root + ("/" + path if path else ""))

    def update(self, paths):
        self._ref().update(paths)

    def delete(self, path):
        self._ref(path).delete()

    def upload(self, path, data):
        self._bucket.blob(self.root + "/" + path).upload_from_string(data, content_type="image/jpeg")

    def delete_blob(self, path):
        from google.api_core.exceptions import NotFound
        try:
            self._bucket.blob(self.root + "/" + path).delete()
        except NotFound:
            pass

    def get_harvested(self):
        out = []
        for crop in CROPS:  # needs .indexOn ["harvested"] under detections/$crop
            res = self._ref("detections/" + crop).order_by_child("harvested").equal_to(True).get() or {}
            out += [{"crop": crop, "fruitId": k, "harvestedAt": v["harvestedAt"]}
                    for k, v in res.items() if isinstance(v, dict) and v.get("harvestedAt")]
        return out

    def get_frame_requests(self):
        return self._ref("frame_requests").get() or {}
