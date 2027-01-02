"""Ultralytics adapters (OpenVINO folders on the Mini PC). Not unit-tested: needs the real weights."""
import logging
import os
from .config import CPU_THREADS
from .models import build_crop_map

log = logging.getLogger(__name__)

EVAL_FILES = {"tomato": "best_class_tomato", "eggplant": "best_class_eggplant", "bell_pepper": "best_class_bellpepper"}


def limit_openvino_threads(threads):
    """Ultralytics has no OpenVINO thread option, so add it to every compile. AUTO is moved to CPU:
    some versions choose AUTO, which also loads the Intel GPU and would skip the limit.
    It stays installed: Ultralytics compiles a model at its first prediction, not at load."""
    import openvino as ov
    original = getattr(ov.Core.compile_model, "_original", ov.Core.compile_model)

    def compile_model(self, model, device_name=None, config=None, **kwargs):
        if device_name not in (None, "AUTO", "CPU"):
            return original(self, model, device_name, config, **kwargs)
        config = dict(config or {}, INFERENCE_NUM_THREADS=threads)
        compiled = original(self, model, "CPU", config, **kwargs)
        log.info("OpenVINO model compiled with %s CPU thread(s)", compiled.get_property("INFERENCE_NUM_THREADS"))
        return compiled

    compile_model._original = original
    ov.Core.compile_model = compile_model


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
        limit_openvino_threads(CPU_THREADS)
        orch = UltralyticsOrch(os.path.join(model_dir, "best_orch" + suffix))
        evals = {c: UltralyticsEval(os.path.join(model_dir, f + suffix)) for c, f in EVAL_FILES.items()}
    except Exception as e:
        from .models import StartupError
        raise StartupError("a model failed to load: %s" % e)
    cmap = build_crop_map(orch.names, {c: e.classes for c, e in evals.items()})
    return orch, evals, cmap