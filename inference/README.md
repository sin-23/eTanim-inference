# e-Tanim Mini PC AI inference

Follows `etanim_inference_PRD.md`. Every 10 minutes it reads 3 cameras, finds each fruit, grades it, tracks it, and writes events to Firebase.

## Setup (Mini PC)
1. `pip install -r requirements.txt`
2. On the dev machine, once: `python export_openvino.py <folder with the 4 .pt files>`, then copy `models/` to the Mini PC.
3. Copy `.env.example` to your environment (never commit it or the key). Set `ETANIM_SYSTEM_ID`, `GOOGLE_APPLICATION_CREDENTIALS` (service-account key path), `ETANIM_DB_URL`, `ETANIM_BUCKET`.
4. Add `".indexOn": ["harvested"]` under `detections/$crop` in `database.rules.json` (harvest check query).
5. Run: `python -m etanim_inference`

## Tests
`pip install -r requirements-dev.txt && python -m pytest` (fake models, clock and Firebase).
AT-1: `python at1_check.py <pt folder> <20 validation images folder>`.
AT-25 (real timing and memory) must be measured on the Mini PC.
