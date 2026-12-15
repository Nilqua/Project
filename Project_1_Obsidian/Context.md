# โครงสร้างโค้ดและบริบทโครงงาน (Project Thesis)

> **รหัสโครงงาน:** `BSCS69T1-13` — ระบบประเมินประสิทธิภาพการบริการของพนักงานคอลเซนเตอร์ด้วยการวิเคราะห์อารมณ์จากสัญญาณเสียงพูด และการเรียนรู้เชิงลึก  
> **ขอบเขต:** รวม **Project 1** (ข้อเสนอและรากฐาน — เสร็จแล้ว) + **Project 2** (ครึ่งหลัง — กำลังดำเนินการ) เป็น **Project thesis** ต่อเนื่อง

## ทีมงานและหน้าที่
- **ธนากร ฉายกองบุญ** (`660710083`): สกัดคุณลักษณะเสียง, โมเดล AI & Rating Engine, Web Backend (FastAPI)
- **ฉัตรมงคล สุรภาคย์พงศ์** (`660710587`): อัปโหลด/เตรียมสัญญาณเสียง, Web Frontend & Dashboard (React — repo ของ Top: `https://github.com/EXTOP18/Vibedesk-website`)
- **อาจารย์ที่ปรึกษา:** ผศ.ดร.วีณาวดี ม่วงอ้น (`CPL24`)

## โครงสร้างโฟลเดอร์ (`/home/naslia/Study/Project1/`)
- `Dataset_local/` *(นอก git, บน SSD เครื่อง)* — ชุดข้อมูลพร้อมใช้งานออฟไลน์หลังถอด `Hard D`:
  - `ThaiSER/` (13 GB, `61,972` ไฟล์ `.flac` + `emotion_label.json`)
  - `ThaiH2H_selected_15/` (`15` สายคัดสรร, `380` ท่อนพูด: `30` stereo `.wav`, `15` mixed `.wav`, `30` `.txt`, `selected_15_manifest.json`)
- `Code/` — Git repo หลัก (`main`), ใช้ Python 3.12.13 (`.venv` via `uv`)
  - `Dataset` -> symlink ไป `/run/media/naslia/Hard D/Dataset` (นอก git)
  - `labeling_app/` — เว็บแอปช่วยติดป้าย Thai-H2H สไตล์ Talmo Monochrome + `matugen` (`FastAPI + SQLite` บน `127.0.0.1:8085` ผ่าน `ser-labeling.service`, เชื่อมการ์ดใน `homeDashboard`, รองรับ Cloudflare Tunnel; โฟลเดอร์ `labeling_app/data/` ที่เก็บคลิป `.mp3`, `labeling.db`, `initial_codes.txt` ถูก gitignore ไว้ และมี `scripts/teardown.sh` สำหรับถอดระบบหลังเก็บข้อมูลเสร็จ)
  - `Project_1_Obsidian/` -> เชื่อม symlink มาที่ `Nowa/Projects/Project thesis` (ไฟล์ `Advice/` ถูก gitignore ไว้)
  - `outputs/` (นอก git) แบ่งเป็น `experiments/`, `real_calls/`, `samples/`, `archive/`
  - *คำเตือน*: active scripts ใช้ relative `PROJECT_ROOT` ทั้งหมดแล้ว (เหลือเฉพาะ `.venv` และไฟล์ใน `scripts/archive/` ที่ยังอ้างอิงพาธ `/home/naslia/Study/Project1/...` เดิม)
- `Paper/` — เล่มข้อเสนอล่าสุด (`CS02D-V1.4.docx/.pdf`, `CS02S.pdf`, `Project1-Slide.pdf` 57 หน้า อ้างอิง Scherer 2003, IEEE `11303865` และ IEEE `8805181`, `images/`) และร่างเก่าใน `Paper/Archive/`
- `Files/`
  - `Documents/` — ฟอร์มทางการส่งอาจารย์ (`CS00G`, `CS01D/S`, `CS02D/S`, `CP00R`, `tscript`)
  - `Feedback/Proposal-2026-09-21/` — ใบประเมินผลสอบข้อเสนอ (`01-summary-pass.jpg`, `02-reviewer-committee-1.jpg`, `03-reviewer-committee-2.jpg`)
  - `Media/` — `Clip_suggest.mp4`, `meeting1.aac`
  - `References/` — `links.txt` (`arXiv:2310.02281`), เอกสารชี้แจงรายวิชา, และ PDF อ้างอิง

## เครื่องมือและสเปกโมเดล
- **ไลบรารี (`requirements.txt`):** `torch`, `torchaudio`, `transformers`, `datasets`, `librosa`, `soundfile`, `numpy`, `tqdm`, `matplotlib`, `pyannote.audio`, `python-dotenv`, `scikit-learn`
- **โมเดล SER:** `airesearch/wav2vec2-large-xlsr-53-th` (และ Baseline CNN จาก Mel-Spectrogram)
- **คลาสอารมณ์ (5 คลาส):** `Angry` (-2.0), `Frustrated` (-1.0), `Sad` (-0.5), `Neutral` (0.0), `Happy` (+1.0)
- **ค่าเริ่มต้นการวิเคราะห์ (`evaluate_call_center_real.py`):** Sliding Window `4.0s`, Hop `1.0s`, default checkpoint `Models/best_wav2vec_both.pt`, โฟลเดอร์ผลลัพธ์ `outputs/real_calls/`

## สคริปต์หลัก (`Code/scripts/`)
- `data_prep/`: `organize_thaiser.py` (รองรับ `--label_source majority_emo|assigned_emo`, `--mic`, และสร้าง `dataset_manifest.json` + `class_distribution.json`), `mix_audio.py`, `diarize_audio.py`, `cluster_speakers.py`
- `training/`: `train_cnn.py`, `train_wav2vec.py` (อัปเกรดรองรับ `majority_emo` manifest, Data Augmentation 8kHz/Noise/Pitch, AMP FP16 + Gradient Checkpointing + Dynamic Padding + Grad Accum สำหรับ VRAM 4 GB, `--class_weights`, และ Confusion Matrix plot), `run_experiments.py` (รองรับ `--dry_run`, `--report`)
- `evaluation/`: `scoring_engine.py` (โมดูล EMA/MA smoothing, สูตรคะแนน 3 แบบ `S_peak_end` / `S_full_avg` / `S_hybrid` + Supervisor Flag, Auto Role Assignment, Critical Moments, Spearman/Pearson/MAE), `evaluate_scoring_15calls.py` (ประเมิน 3 ชั้นบน 15 สาย + พล็อตกราฟ 4 รูป 300 DPI ทั้งโหมด `--from_labels_only` และ `--model_path`), `evaluate_call_center_real.py` — รันโมเดลกับสายจริง Thai-H2H + สร้างกราฟรายสาย 300 DPI
- `archive/`: `rename_h2h_final.py`, `test_match.py`, `pipeline_test.py`, `use_graph.py`, `extract_emotion_samples.py`, `generate_call_center_graphs.py` (เก็บสคริปต์ทดลอง/เดโม Project 1 ไว้อ้างอิง)

## ผลทดลองระยะที่ 1 (`outputs/experiments/experiment_results_summary.md`)
- **Wav2Vec2 Accuracy:** Sentence `78.42%` | Both `76.25%` | Improvisation `70.28%`
- **CNN Accuracy:** Sentence `56.56%` | Both `50.00%` | Improvisation `48.12%`
- **ข้อสังเกตสายจริงจากสไลด์สอบ (`Project1-Slide.pdf` หน้า 51–53):** บนสายจริง Thai-H2H (`#477`, `#474`, `#1099`) โมเดล `Wav2Vec2 Both` ให้เส้นอารมณ์สมจริงกว่า `Sentence` (ซึ่งเทไป `Frustrated` เกือบตลอดสาย)

## บันทึกที่เกี่ยวข้อง
- [[Labeling-Web-Plan|แผนการสร้างเว็บติดป้าย (Approved)]]
- [[Requirements|ข้อกำหนดและขอบเขต Project 2]]
- [[References-and-Scoring-Rubric|งานวิจัยอ้างอิงและเกณฑ์ Rubric]]
- [[Labeling-Web-Spec|โครงร่างเว็บติดป้าย (Labeling Web)]]
- [[plan|แผนงานโครงการ]]
- [[Todo|รายการงาน (Todo)]]
- [[Feedback|ฟีดแบ็กกรรมการและทิศทาง Project 2]]
