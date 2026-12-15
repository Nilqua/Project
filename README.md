# Call Center Emotion Analysis (`BSCS69T1-13`)

ระบบประเมินประสิทธิภาพการบริการของพนักงานคอลเซนเตอร์ด้วยการวิเคราะห์อารมณ์จากสัญญาณเสียงพูด และการเรียนรู้เชิงลึก
แยกเสียงพนักงานกับลูกค้าออกจากกัน แล้ววิเคราะห์อารมณ์ตลอดสาย เพื่อสร้างกราฟติดตามอารมณ์และประเมินคุณภาพการบริการ

## Current Stage (Project 2 — 2/2569)

- **สถานะปัจจุบัน:** ผ่านสอบข้อเสนอ **Project 1** แล้ว (`2026-09-21`) — กำลังพัฒนา **Project 2**
- **กำหนดการสำคัญ (อัปเดต `2026-12-15`):**
  - `2026-12-23` (พุธ): นัดเข้าพบอาจารย์ที่ปรึกษา (ผศ.ดร.วีณาวดี ม่วงอ้น)
  - `2026-12-29`: ส่งคำร้อง + เอกสารสอบ Midway (`CS03S/D`)
  - **`2027-01-08` (ศุกร์):** สอบ **Midway Project 2**
  - **`2027-03-13` (เสาร์):** สอบ **Final Project 2**
  - `2027-05-03`: ส่งเล่มรายงานฉบับสมบูรณ์ (`CS05D`)
- **ทีมงาน:**
  - **ธนากร ฉายกองบุญ (`660710083`):** AI/SER Pipeline, Scoring Engine, FastAPI Backend
  - **ฉัตรมงคล สุรภาคย์พงศ์ (`660710587` / Top):** Audio Prep, Visualization/Graphs & React Frontend ([Vibedesk-website](https://github.com/EXTOP18/Vibedesk-website))

## Project Structure

```text
Code/
├── labeling_app/                         # เว็บ Self-Labeling 3 ผู้ประเมิน (FastAPI + SQLite)
│   ├── backend/                          # API, Auth, Fleiss' Kappa / ICC / Alpha / CSV-JSON Export
│   ├── static/                           # Talmo Monochrome SPA (Mobile & PC)
│   ├── scripts/                          # prepare_data.py, teardown.sh
│   └── tests/                            # Unit & API tests
├── scripts/
│   ├── data_prep/
│   │   ├── organize_thaiser.py           # เตรียม ThaiSER รองรับ --label_source majority_emo|assigned_emo + manifest
│   │   ├── mix_audio.py                  # ผสมเสียง left/right เป็น 16kHz mono
│   │   ├── diarize_audio.py              # แยกเสียงคนพูด (pyannote.audio 3.1)
│   │   └── cluster_speakers.py           # สกัด Speaker Embedding & Clustering
│   ├── training/
│   │   ├── train_cnn.py                  # Baseline CNN + Mel-Spectrogram
│   │   ├── train_wav2vec.py              # Fine-tune Wav2Vec 2.0 (รองรับ majority_emo, --augment, AMP FP16/4GB VRAM)
│   │   └── run_experiments.py            # รัน 6 configs (2 models × 3 subsets) + สรุปผล
│   ├── evaluation/
│   │   ├── scoring_engine.py             # EMA/MA smoothing, สูตรคะแนน, Auto Role Assignment, Critical Moments, Spearman/Pearson/MAE
│   │   ├── evaluate_scoring_15calls.py   # ประเมิน 3 ชั้นบน 15 สาย + สร้างกราฟภาพรวม 4 รูป & ภาพสรุปรายสาย 1 หน้า
│   │   └── evaluate_call_center_real.py  # วิเคราะห์สายจริงรายสาย + สร้างกราฟ 300 DPI
│   └── archive/                          # สคริปต์ต้นแบบ Project 1 (เก็บอ้างอิง)
├── tests/
│   └── test_scoring_and_prep.py          # Unit tests สำหรับ organize_thaiser & scoring_engine (pytest)
├── Dataset/                              # ชุดข้อมูลเสียง (นอก git)
├── Models/                               # โมเดลที่เทรนแล้ว (นอก git)
├── outputs/                              # ผลลัพธ์และกราฟ (นอก git)
└── Project_1_Obsidian/                   # เอกสารแผนงาน ฟีดแบ็ก และบันทึกการประชุม
    ├── Requirements.md                   # ข้อกำหนดและขอบเขต Project 2
    ├── References-and-Scoring-Rubric.md  # งานวิจัยอ้างอิงและเกณฑ์ Human QA Rubric
    ├── Feedback.md                       # ฟีดแบ็กกรรมการ Project 1 + อาจารย์ที่ปรึกษา (15 ธ.ค.)
    ├── Advisor-Meeting-2026-12-15.md     # สรุปความคืบหน้าและประเด็นปรึกษา 15 ธ.ค.
    ├── Context.md
    ├── plan.md
    └── Todo.md
```

## Quick Guide สำหรับปรับแต่งกราฟและการแสดงผล (Graph & Visualization Handoff)

โค้ดสร้างกราฟต้นแบบปัจจุบันอยู่ที่ `scripts/evaluation/evaluate_scoring_15calls.py`:
- `save_single_call_summary_plot(...)` — สร้างภาพสรุปรายสาย 1 หน้า (4 ช่อง: การ์ดคะแนน 3 สูตร + Supervisor Flag, Dual-Track Emotion Timeline เกลี่ยด้วย EMA, Phase Shift ต้น/กลาง/ท้าย, และ Class Distribution รายสาย)
- `save_plots(...)` — สร้างกราฟภาพรวม 15 สาย 4 รูป (`01_formula_comparison_15calls.png`, `02_correlation_scatter_3formulas.png`, `03_class_distribution.png`, `04_ema_smoothing_comparison.png`)
- **หมายเหตุหลังคุยกับอาจารย์ (`2026-12-15`):** ทั้งโครงสร้างกราฟและสูตรคะแนนกำลังปรับให้ง่ายและอ่านชัดขึ้น (แผนสูตรใหม่เทียบ `Equal Average` vs `3-Phase Weighted (CV Tuned)` vs `Scenario Rubric (BARS)` หลังได้ผลติดป้ายจริงครบ 3 คน — ดูรายละเอียดใน `Project_1_Obsidian/Todo.md` และ `Feedback.md`)

```bash
# รันทดสอบสร้างกราฟจากไฟล์ export JSON (ไม่ต้องใช้ GPU / PyTorch)
python scripts/evaluation/evaluate_scoring_15calls.py \
  --export_json outputs/labeling_exports/mock_dev_fixture/full_export.json \
  --from_labels_only \
  --plot_calls 1 530

# รันวัดผลครบ 3 ชั้นด้วยโมเดล Wav2Vec2 จริง + เสียง Stereo 15 สาย
python scripts/evaluation/evaluate_scoring_15calls.py \
  --export_json outputs/labeling_exports/final/full_export.json \
  --model_path Models/best_wav2vec_both_majority_emo_aug.pt

# รัน Unit Tests
pytest tests/test_scoring_and_prep.py -v
```

## Getting Started (Training & Data Prep)

### 1. สร้าง Virtual Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. เตรียมข้อมูล ThaiSER (`majority_emo` หรือ `assigned_emo`)

```bash
# สร้าง dataset_manifest.json + class_distribution.json ด้วยป้าย majority_emo (แนะนำสำหรับ Project 2)
python scripts/data_prep/organize_thaiser.py \
  --label_source majority_emo \
  --mic con \
  --mode manifest_only
```

### 3. เทรนโมเดล Wav2Vec 2.0 (Project 2 — รองรับ Augmentation & VRAM 4 GB)

```bash
# Dry-run ตรวจสอบ pipeline
python scripts/training/train_wav2vec.py \
  --data_dir Dataset/ThaiSER_cleaned_majority_con \
  --label_source majority_emo \
  --augment --dry_run

# เทรนจริงด้วย majority_emo + Call-Center Data Augmentation (8kHz phone bandpass, noise, gain, speed/pitch)
python scripts/training/train_wav2vec.py \
  --data_dir Dataset/ThaiSER_cleaned_majority_con \
  --label_source majority_emo \
  --augment --class_weights \
  --batch_size 2 --grad_accum 8 --epochs 5
```

ผลลัพธ์จะถูกบันทึกใน `outputs/experiments/` (JSON, Confusion Matrix, Class Distribution plot) และ checkpoint ใน `Models/`

### 4. รัน Speaker Diarization (Mono Audio)

ต้องมี [Hugging Face Token](https://huggingface.co/settings/tokens) ในไฟล์ `.env` (`HF_TOKEN=...`) และกด Accept เงื่อนไขของ `pyannote/speaker-diarization-3.1`:

```bash
python scripts/data_prep/mix_audio.py
python scripts/data_prep/diarize_audio.py --audio_path Dataset/ThaiH2H/mixed_audio/1_mixed.wav
```

## Tech Stack

- **AI / Audio:** PyTorch, Transformers (`airesearch/wav2vec2-large-xlsr-53-th`), `pyannote.audio 3.1`, `librosa`, `scikit-learn`, `matplotlib`
- **Web / Labeling:** FastAPI, Uvicorn, SQLite (WAL), React ([Vibedesk-website](https://github.com/EXTOP18/Vibedesk-website))
