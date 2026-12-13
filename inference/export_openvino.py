"""Run once on the development machine (FR-1). Writes OpenVINO folders into models/."""
import os, shutil, sys
from ultralytics import YOLO

SRC = sys.argv[1] if len(sys.argv) > 1 else "."
JOBS = [("best_orch", 640), ("best_class_tomato", 384), ("best_class_eggplant", 384), ("best_class_bellpepper", 384)]
os.makedirs("models", exist_ok=True)
for name, size in JOBS:
    out = YOLO(os.path.join(SRC, name + ".pt")).export(format="openvino", imgsz=size, half=False, int8=False)
    dest = os.path.join("models", name + "_openvino_model")
    if os.path.abspath(out) != os.path.abspath(dest):  # already in place when SRC is "models"
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(out, dest)
    print("exported", dest)