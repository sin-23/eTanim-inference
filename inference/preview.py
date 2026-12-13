"""Shows the pipeline step by step on live video or one image. Press q to quit.
Left: orchestrator boxes (green = kept, gray = below 0.70, discarded).
Right: for each kept fruit, its crop, the crop name, and the evaluator's stage probabilities.
Stop the service first: a camera can usually be opened by one program at a time.
Usage: python preview.py 0        (camera 0)
       python preview.py photo.jpg (one image)"""
import sys
import cv2
import numpy as np
from etanim_inference.config import CUTOFF

THUMB, ROW, PANEL_W = 110, 130, 360
GREEN, GRAY, WHITE = (0, 200, 0), (150, 150, 150), (255, 255, 255)


def render(frame, orch, evals, cmap):
    view, rows = frame.copy(), []
    h, w = frame.shape[:2]
    for name, conf, box in orch.detect(frame):
        x1, y1, x2, y2 = (int(v) for v in box)
        kept = conf >= CUTOFF and name in cmap
        cv2.rectangle(view, (x1, y1), (x2, y2), GREEN if kept else GRAY, 2)
        label = "%s %.2f%s" % (name, conf, "" if kept else " discarded")
        cv2.putText(view, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN if kept else GRAY, 2)
        if kept:
            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if crop.size:
                rows.append((crop, name, conf, cmap[name], evals[cmap[name]].classify(crop)))
    panel = np.zeros((max(h, ROW * max(1, len(rows))), PANEL_W, 3), np.uint8)
    for i, (crop, name, conf, crop_key, probs) in enumerate(rows):
        y = i * ROW
        s = THUMB / max(crop.shape[:2])
        th = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        panel[y + 5:y + 5 + th.shape[0], 5:5 + th.shape[1]] = th
        cv2.putText(panel, "1 orchestrator: %s %.2f" % (name, conf), (125, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
        cv2.putText(panel, "2 evaluator: %s" % crop_key, (125, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
        for j, (stage, p) in enumerate(sorted(probs.items(), key=lambda kv: -kv[1])):
            cv2.putText(panel, "%s %.2f" % (stage, p), (125, y + 71 + j * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        GREEN if j == 0 else GRAY, 1)
    if panel.shape[0] > view.shape[0]:
        view = np.vstack([view, np.zeros((panel.shape[0] - view.shape[0], w, 3), np.uint8)])
    return np.hstack([view, panel[:view.shape[0]]] if panel.shape[0] >= view.shape[0] else
                     [view, np.vstack([panel, np.zeros((view.shape[0] - panel.shape[0], PANEL_W, 3), np.uint8)])])


def main():
    from etanim_inference.models_real import load_models
    src = sys.argv[1] if len(sys.argv) > 1 else "0"
    orch, evals, cmap = load_models("models")
    title = "e-Tanim pipeline preview (q to quit)"
    if not src.isdigit():
        img = cv2.imread(src)
        cv2.imshow(title, render(img, orch, evals, cmap))
        cv2.waitKey(0)
        return
    cap = cv2.VideoCapture(int(src))
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(title, render(frame, orch, evals, cmap))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()