"""Ultralytics adapters (OpenVINO folders on the Mini PC). Not unit-tested: needs the real weights."""
import os
from .models import build_crop_map

EVAL_FILES = {"tomato": "best_class_tomato", "eggplant": "best_class_eggplant", "bell_pepper": "best_class_bellpepper"}


class UltralyticsOrch:
    def __init__(self, path):
        from ultralytics import YOLO
        self.m = YOLO(path, task="detect")
        self.names = [self.m.names[i] for i in sorted(self.m.names)]

    def detect(self, frame):
        r = self.m.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
        return [(r.names[int(b.cls)], float(b.conf), tuple(float(v) for v in b.xyxy[0])) for b in r.boxes]


class UltralyticsEval:
    def __init__(self, path):
        from ultralytics import YOLO
        self.m = YOLO(path, task="classify")
        self.classes = [self.m.names[i] for i in sorted(self.m.names)]

    def classify(self, img):
        p = self.m.predict(img, imgsz=384, verbose=False)[0].probs.data.tolist()
        return dict(zip(self.classes, p))


def load_models(model_dir, suffix="_openvino_model"):
    try:
        orch = UltralyticsOrch(os.path.join(model_dir, "best_orch" + suffix))
        evals = {c: UltralyticsEval(os.path.join(model_dir, f + suffix)) for c, f in EVAL_FILES.items()}
    except Exception as e:
        from .models import StartupError
        raise StartupError("a model failed to load: %s" % e)
    cmap = build_crop_map(orch.names, {c: e.classes for c, e in evals.items()})
    return orch, evals, cmap
