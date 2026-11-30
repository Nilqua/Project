# Call Center Emotion Analysis

ระบบวิเคราะห์อารมณ์จากเสียงสนทนาใน Call Center โดยใช้ Deep Learning
แยกเสียงพนักงานกับลูกค้าออกจากกัน แล้ววิเคราะห์อารมณ์ตลอดสาย เพื่อประเมินคุณภาพการบริการ

## Current Stage (Project 2 — 2/2569)

- **สถานะปัจจุบัน:** ผ่านสอบข้อเสนอ **Project 1** แล้ว (`2026-09-21`) — เริ่มพัฒนา **Project 2** (ส่งคำร้อง + เอกสาร Midway `CS03S/D` วันที่ `2026-12-29` | สอบ Midway `2027-01-04 – 2027-01-10` | สอบ Final `2027-03-15 – 2027-03-21`)
- **โฟกัสหลักรอบนี้ (ตามข้อเสนอแนะกรรมการ):** Ground-truth dataset + majority-vote self-labeling, EMA smoothing & Role Assignment, สูตรให้คะแนนหลายแบบ (ต้น+ท้าย vs เฉลี่ย/ทั้งสาย) พร้อมงานวิจัยรองรับ + Score Visualization + Class Distribution, และ Web Dashboard ที่มีเครื่องเล่นเสียงคู่กราฟ

## Project Structure

```
Code/
├── scripts/
│   ├── data_prep/                    # สคริปต์เตรียมข้อมูล
│   │   ├── organize_thaiser.py       # จัดระเบียบ ThaiSER dataset
│   │   ├── mix_audio.py              # ผสมเสียง left/right เป็น 16kHz mono
│   │   ├── diarize_audio.py          # แยกเสียงคนพูด (Speaker Diarization)
│   │   └── cluster_speakers.py       # สกัด Speaker Embedding & Clustering
│   ├── training/                     # สคริปต์เทรนโมเดล
│   │   ├── train_cnn.py              # Baseline CNN + Mel-Spectrogram
│   │   ├── train_wav2vec.py          # Fine-tune Wav2Vec 2.0 (XLSR-53-TH)
│   │   └── run_experiments.py        # รัน 6 configs (2 models × 3 subsets) + สรุปผล
│   ├── evaluation/                   # สคริปต์ทดสอบและประเมินผล
│   │   └── evaluate_call_center_real.py  # วิเคราะห์สายจริง + คำนวณ Service Score & Graphs
│   └── archive/                      # สคริปต์ต้นแบบ Project 1 และเดโมจำลอง (เก็บอ้างอิง)
├── Dataset/                          # ชุดข้อมูลเสียง (ไม่เข้า git)
├── Models/                           # โมเดลที่เทรนแล้ว (ไม่เข้า git)
├── outputs/                          # ผลลัพธ์ (ไม่เข้า git)
│   ├── experiments/                  # ผลรัน 6-Matrix บน ThaiSER
│   ├── real_calls/                   # กราฟและ CSV จากสายจริง Thai-H2H
│   ├── samples/                      # ตัวอย่างคลิปเสียงแยกตามอารมณ์
│   └── archive/                      # กราฟเดโมและผลทดสอบรุ่นแรก
└── Project_1_Obsidian/                   # เอกสารแผนงานและบันทึก Project 1 & 2
    ├── Requirements.md                   # ข้อกำหนดและขอบเขตระบบ Project 2
    ├── Labeling-Web-Spec.md              # โครงร่างเว็บช่วยติดป้าย Thai-H2H
    ├── References-and-Scoring-Rubric.md  # งานวิจัยอ้างอิงและเกณฑ์ Rubric
    ├── Context.md
    ├── Feedback.md
    ├── plan.md
    └── Todo.md
```

## Phases

| Phase | รายละเอียด | สถานะ |
|-------|-----------|-------|
| 1. Emotion Model | เทรนโมเดลจับอารมณ์จากเสียงภาษาไทย (ThaiSER 6-Matrix Experiments) | ✅ เสร็จสิ้น (Project 1) |
| 2. Call Analysis Pipeline | แยกเสียงคนพูด (Diarization) → Sliding Window 4s/1s → Role Assignment & Ground-Truth Validation | 🔄 กำลังต่อยอด (Project 2) |
| 3. Agent Performance | ทดลองสูตรให้คะแนนหลายแบบ (ต้น+ท้าย / เฉลี่ย / ทั้งสาย) พร้อมงานวิจัยรองรับและ Class Distribution | 🔄 กำลังต่อยอด (Project 2) |
| 4. Web Dashboard | แดชบอร์ดอัปโหลดเสียง, กราฟอารมณ์คู่ขนาน และเครื่องเล่นเสียงคู่กราฟ (FastAPI + React) | 📋 แผนหลัก Project 2 |

## Datasets

- **ThaiSER** — ชุดข้อมูลอารมณ์เสียงภาษาไทย (5 อารมณ์: Angry, Happy, Neutral, Sad, Frustrated)
  - ที่มา: [vistec-AI/dataset-releases](https://github.com/vistec-AI/dataset-releases/releases/tag/v1)
- **Thai H2H** — เสียงสนทนา Call Center จริง แยกซ้าย-ขวา (พนักงาน-ลูกค้า) พร้อม transcript

## Getting Started

### 1. สร้าง Virtual Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. เตรียมข้อมูล ThaiSER (Phase 1)

ดาวน์โหลด ThaiSER dataset แล้ววางไว้ที่ `Dataset/ThaiSER/`

```bash
python scripts/data_prep/organize_thaiser.py
```

### 3. เทรนโมเดลจับอารมณ์

```bash
# Baseline CNN (default: both subsets, 10 epochs)
python scripts/training/train_cnn.py

# CNN เฉพาะ subset + กำหนด epochs
python scripts/training/train_cnn.py --subset sentence --epochs 30 --save_model

# Wav2Vec 2.0 (ต้องมี GPU)
python scripts/training/train_wav2vec.py

# Wav2Vec 2.0 เฉพาะ subset
python scripts/training/train_wav2vec.py --subset improvisation --epochs 10 --save_model
```

### 3.1 รัน Experiment Matrix (6 configs)

```bash
# รันทั้ง 6 configurations (CNN/Wav2Vec × sentence/improvisation/both)
python scripts/training/run_experiments.py

# Dry run (ทดสอบ pipeline โดยไม่เทรนจริง)
python scripts/training/run_experiments.py --dry_run

# สร้างตารางสรุปจาก JSON ที่มีอยู่แล้ว
python scripts/training/run_experiments.py --report
```

ผลลัพธ์จะอยู่ใน `outputs/experiments/` เป็น JSON + Markdown summary table
วัดผล 4 metrics: **Accuracy, Precision, Recall, F1-Score** (macro + per-class)

### 4. เตรียมข้อมูล Thai H2H (Phase 2)

วางข้อมูล Thai H2H ไว้ที่ `Dataset/ThaiH2H/` แล้วผสมเสียงเป็น mono 16kHz:

```bash
python scripts/data_prep/mix_audio.py
```

### 5. รัน Speaker Diarization

ต้องมี [Hugging Face Token](https://huggingface.co/settings/tokens) ในไฟล์ `.env` (`HF_TOKEN=...`) และกด Accept ที่:
- [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
- [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

```bash
python scripts/data_prep/diarize_audio.py --audio_path Dataset/ThaiH2H/mixed_audio/1_mixed.wav
```

### 6. วิเคราะห์สายสนทนาจริงและประเมินคุณภาพการบริการ (Phase 2 & 3)

วิเคราะห์เสียงสนทนาจริงจากชุดข้อมูล `Dataset/h2h_labeling/` (default checkpoint: `Models/best_wav2vec_both.pt`) คำนวณ Continuous Valence ด้วยเทคนิค Sliding Window (Window 4.0s, Hop 1.0s) และสร้างกราฟ QA 3 รูปแบบ (Dual-Track Timeline, Phase Shift, Service Score Card):

```bash
python scripts/evaluation/evaluate_call_center_real.py --call_id 1
# กำหนดพาธเองได้ผ่าน --model_path, --labeling_dir, --output_dir
```

ผลลัพธ์กราฟจะถูกบันทึกใน `outputs/real_calls/`

## Tech Stack

- **PyTorch** — Deep Learning framework
- **Wav2Vec 2.0 (XLSR-53-TH)** — Pre-trained speech model สำหรับภาษาไทย
- **pyannote.audio** — Speaker Diarization (แยกเสียงคนพูด)
- **librosa** — Audio feature extraction
- **scikit-learn** — Evaluation metrics (Accuracy, Precision, Recall, F1)
