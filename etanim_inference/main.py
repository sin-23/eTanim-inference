import logging, os, sys
from .config import Settings, ConfigError
from .models import StartupError
from .timeutil import Clock
from .scheduler import Scheduler


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("etanim")
    try:
        s = Settings.from_env(os.environ)
        from .models_real import load_models
        orch, evals, cmap = load_models(s.model_dir)
        from .models import Pipeline
        pipeline = Pipeline(orch, evals, cmap)
    except (ConfigError, StartupError) as e:
        log.error("refusing to start: %s", e)
        return 2
    import cv2
    from .store import Store
    from .camera import CameraReader
    from .archive import Archive
    from .dailylog import DailyLog
    from .service import Service
    from .firebase_client import FirebaseClient, OfflineClient
    try:
        client = FirebaseClient(s.system_id, s.key_path, s.db_url, s.bucket)
    except Exception as e:  # FR-3: keep running, writes queue
        log.error("Firebase not available (%s); writes will queue", e)
        client = OfflineClient()
    os.makedirs(s.data_dir, exist_ok=True)
    svc = Service(s.cameras, CameraReader(cv2.VideoCapture), Archive(s.data_dir), pipeline,
                  Store(os.path.join(s.data_dir, s.db_name)), client, Clock(), DailyLog(s.data_dir),
                  lambda p: cv2.imread(p))
    log.info("models loaded; waiting for the next 10-minute mark (cameras %s)", s.cameras)
    Scheduler(Clock(), svc.run_pass, svc.check_requests).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())