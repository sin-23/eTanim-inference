from dataclasses import dataclass

MIN = 60_000
HOUR = 60 * MIN
DAY = 24 * HOUR

PASS_MS = 1 * MIN
CPU_THREADS = 3  # OpenVINO threads; fewer = less heat and power, slower pass (i5-8500 has 6 cores)
BURST, MIN_VALID, BURST_GAP_S = 5, 3, 1.0
CUTOFF = 0.70
GROUP_IOU, GROUP_MIN_FRAMES = 0.5, 3
MATCH_IOU = 0.3
HOLD_N, HOLD_WINDOW, CAND_DROP = 3, 4, 3
EXPIRY_MS = 7 * DAY
REMINDER_MS = 24 * HOUR
CHECK_DELAY_MS = HOUR
CAP_AUTO, CAP_REQ = 120, 30
IMG_MAX = 640
BUCKET_LIMIT = 4_000_000_000
BUCKET_HIGH, BUCKET_LOW = 0.9, 0.3
DISK_WARN, DISK_STOP = 20e9, 5e9
MIN_YEAR = 2026
GARDEN_OFFSET_MS = 8 * HOUR
CROPS = ("tomato", "eggplant", "bell_pepper")
STAGES = ("damaged", "ripe", "underripe")
PREFIX = {"tomato": "T", "eggplant": "E", "bell_pepper": "B"}


class ConfigError(Exception):
    pass


@dataclass
class Settings:
    system_id: str
    key_path: str
    db_url: str
    bucket: str
    cameras: list
    data_dir: str = "data"
    model_dir: str = "models"
    db_name: str = "etanim.db"

    @classmethod
    def from_env(cls, env):
        need = {"ETANIM_SYSTEM_ID": "system_id", "GOOGLE_APPLICATION_CREDENTIALS": "key_path",
                "ETANIM_DB_URL": "db_url", "ETANIM_BUCKET": "bucket"}
        missing = [k for k in need if not env.get(k)]
        if missing:
            raise ConfigError("missing settings: " + ", ".join(missing))
        cams = [int(x) for x in env.get("ETANIM_CAMERAS", "0,1,2").split(",") if x.strip()]
        return cls(**{v: env[k] for k, v in need.items()}, cameras=cams,
                   data_dir=env.get("ETANIM_DATA_DIR", "data"), model_dir=env.get("ETANIM_MODEL_DIR", "models"))