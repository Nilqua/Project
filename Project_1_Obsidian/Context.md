# Project Thesis — Codebase & Context Map

> **Project ID**: `BSCS69T1-13` — Call Center Service Performance Evaluation Using Speech Emotion Analysis and Deep Learning  
> **Scope**: รวม **Project 1** (ข้อเสนอและรากฐาน — จบแล้ว) + **Project 2** (กลางทาง–ครึ่งหลัง — กำลังดำเนินการ) เป็น **Project thesis** ต่อเนื่อง

## Team & Roles
- **ธนากร ฉายกองบุญ** (`660710083`): Feature extraction, โมเดล AI & Rating Engine, Web Backend (FastAPI/Flask)
- **ฉัตรมงคล สุรภาคย์พงศ์** (`660710587`): Audio upload/preprocessing, Web Frontend & Dashboard (React/HTML5)
- **อาจารย์ที่ปรึกษา**: ผศ.ดร.วีณาวดี ม่วงอ้น (`CPL24`)

## Directory Layout (`/home/naslia/Study/Project1/`)
- `Code/` — Git repo หลัก (`main`), ใช้ Python 3.12.13 (`.venv` via `uv`)
  - `Dataset` -> symlink ไป `/run/media/naslia/Hard D/Dataset` (นอก git)
  - `Project_1_Obsidian/` -> เชื่อม symlink มาที่ `Nowa/Projects/Project thesis` (ไฟล์ `Advice/` ถูก gitignore ไว้)
  - `outputs/` (นอก git) แบ่งเป็น `experiments/`, `real_calls/`, `samples/`, `archive/`
  - *คำเตือน*: active scripts ใช้ relative `PROJECT_ROOT` ทั้งหมดแล้ว (เหลือเฉพาะ `.venv` และไฟล์ใน `scripts/archive/` ที่ยังอ้างอิงพาธ `/home/naslia/Study/Project1/...` เดิม)
- `Paper/` — เล่มข้อเสนอล่าสุด (`CS02D-V1.4.docx/.pdf`, `CS02S.pdf`, `Project1-Slide.pdf` 57 หน้า อ้างอิง Scherer 2003, IEEE `11303865` และ IEEE `8805181`, `images/`) และร่างเก่าใน `Paper/Archive/`
- `Files/`
  - `Documents/` — ฟอร์มทางการส่งอาจารย์ (`CS00G`, `CS01D/S`, `CS02D/S`, `CP00R`, `tscript`)
  - `Feedback/Proposal-2026-09-21/` — ใบประเมินผลสอบข้อเสนอ (`01-summary-pass.jpg`, `02-reviewer-committee-1.jpg`, `03-reviewer-committee-2.jpg`)
  - `Media/` — `Clip_suggest.mp4`, `meeting1.aac`
  - `References/` — `links.txt` (`arXiv:2310.02281`), เอกสารชี้แจงรายวิชา, และ PDF อ้างอิง

## Tech Stack & Model Specs
- **Libraries (`requirements.txt`)**: `torch`, `torchaudio`, `transformers`, `datasets`, `librosa`, `soundfile`, `numpy`, `tqdm`, `matplotlib`, `pyannote.audio`, `python-dotenv`, `scikit-learn`
- **SER Model**: `airesearch/wav2vec2-large-xlsr-53-th` (และ Baseline CNN จาก Mel-Spectrogram)
- **Classes (5)**: `Angry` (-2.0), `Frustrated` (-1.0), `Sad` (-0.5), `Neutral` (0.0), `Happy` (+1.0)
- **Inference Config (`evaluate_call_center_real.py`)**: Sliding Window `4.0s`, Hop `1.0s`, default checkpoint `Models/best_wav2vec_both.pt`, output `outputs/real_calls/`

## Key Scripts (`Code/scripts/`)
- `data_prep/`: `organize_thaiser.py`, `mix_audio.py`, `diarize_audio.py`, `cluster_speakers.py`
- `training/`: `train_cnn.py`, `train_wav2vec.py`, `run_experiments.py` (รองรับ `--dry_run`, `--report`)
- `evaluation/`: `evaluate_call_center_real.py` — รันโมเดลกับสายจริง Thai H2H + คำนวณ Continuous Valence + สร้างกราฟ 300 DPI
- `archive/`: `rename_h2h_final.py`, `test_match.py`, `pipeline_test.py`, `use_graph.py`, `extract_emotion_samples.py`, `generate_call_center_graphs.py` (เก็บสคริปต์ทดลอง/เดโม Project 1 ไว้อ้างอิง)

## Phase 1 Benchmark (`outputs/experiments/experiment_results_summary.md`)
- **Wav2Vec2 Accuracy**: Sentence `78.42%` | Both `76.25%` | Improvisation `70.28%`
- **CNN Accuracy**: Sentence `56.56%` | Both `50.00%` | Improvisation `48.12%`
- **ข้อสังเกตสายจริงจากสไลด์สอบ (`Project1-Slide.pdf` หน้า 51–53)**: บนสายจริง Thai-H2H (`#477`, `#474`, `#1099`) โมเดล `Wav2Vec2 Both` ให้เส้นอารมณ์สมจริงกว่า `Sentence` (ซึ่งเทไป `Frustrated` เกือบตลอดสาย) — ควรอัปเดต default checkpoint ใน `evaluate_call_center_real.py` จาก `best_wav2vec_sentence.pt` หลังยืนยันกับ ground truth

## Related Notes
- [[plan|Plan]]
- [[Todo|Todo]]
- [[Feedback|Feedback & Next Direction]]
