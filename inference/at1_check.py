"""AT-1: python at1_check.py <pt_dir> <images_dir>. .pt and OpenVINO must agree on >= 95% of images."""
import glob, os, sys
import cv2
from etanim_inference.models_real import UltralyticsOrch, UltralyticsEval, EVAL_FILES

pt_dir, img_dir = sys.argv[1], sys.argv[2]
imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png")))[:20]


def top(d):
    return max(d, key=d.get) if d else None


def agree(pt, ov, fn):
    ok = sum(fn(pt, i) == fn(ov, i) for i in imgs)
    return ok / len(imgs)


frames = [cv2.imread(p) for p in imgs]
def orch_top(m, f):
    r = m.detect(f); return max(r, key=lambda x: x[1])[0] if r else None
res = {"orchestrator": sum(orch_top(UltralyticsOrch(os.path.join(pt_dir, "best_orch.pt")), f) ==
                           orch_top(UltralyticsOrch("models/best_orch_openvino_model"), f) for f in frames) / len(frames)}
for crop, f in EVAL_FILES.items():
    a, b = UltralyticsEval(os.path.join(pt_dir, f + ".pt")), UltralyticsEval("models/%s_openvino_model" % f)
    res[crop] = sum(top(a.classify(x)) == top(b.classify(x)) for x in frames) / len(frames)
print(res)
sys.exit(0 if all(v >= 0.95 for v in res.values()) else 1)
