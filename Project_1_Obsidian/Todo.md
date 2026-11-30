# Project Thesis (`BSCS69T1-13`): Call Center Speech Emotion Analysis & Service Rating

> **Stage: Project 2 Kickoff (อัปเดต 2026-11-30)**: สอบข้อเสนอ **Project 1 ผ่านแล้ว** (2026-09-21) — จัดระเบียบโค้ดเบสและรวมฟีดแบ็กพร้อมเริ่ม **Project 2** (ส่ง `CS03S/D` 29 ธ.ค. | สอบ Midway 4–10 ม.ค. | สอบ Final 15–21 มี.ค.)

## Phase 1: Speech Emotion Recognition (SER) [Completed]
- [x] ดาวน์โหลดและจัดโครงสร้าง ThaiSER Dataset (5 อารมณ์: Angry, Frustrated, Happy, Neutral, Sad)
- [x] พัฒนา Baseline CNN Model จาก Mel-Spectrogram (`train_cnn.py`)
- [x] Fine-tune Wav2Vec 2.0 (`airesearch/wav2vec2-large-xlsr-53-th`)
- [x] รันการทดลองเปรียบเทียบครบ 6 Configurations (2 โมเดล × 3 subsets) พร้อมบันทึกผล 4 metrics (Acc, Precision, Recall, F1)
- [x] บันทึกตารางสรุปผลลงใน `outputs/experiments/experiment_results_summary.md`

## Phase 2: Speaker Diarization & Audio Pipeline [Completed / In Progress]
- [x] เตรียมและจัดระเบียบชุดข้อมูลบทสนทนาจริง Thai-H2H Call Center
- [x] เชื่อมต่อ `pyannote.audio 3.1` สำหรับ Speaker Diarization
- [x] พัฒนาเทคนิค Sliding Window (Window 4.0s, Hop 1.0s) พร้อม Batch Inference บน GPU
- [x] สกัดค่า Continuous Valence จาก Softmax Probabilities
- [x] ทดสอบ Pipeline บนไฟล์สนทนาจริง (`call_1`, `call_2`) ใน `evaluate_call_center_real.py`
- [x] จัดระเบียบโครงสร้างโค้ด สคริปต์ และผลลัพธ์สำหรับเริ่ม Project 2 (แยกสคริปต์เก่าเข้า `scripts/archive/`, ลบ hardcoded paths, อัปเดต default checkpoint เป็น `best_wav2vec_both.pt`)
- [ ] พัฒนาระบบ Role Assignment อัตโนมัติ (ตรวจจับท่อนทักทายเปิดสายของ Agent เพื่อระบุตัวตนคู่สนทนาบน Mono Audio)
- [ ] ทดลองใช้ EMA (Exponential Moving Average) เกลี่ยเส้นอารมณ์บน Sliding Window แทน Moving Average เดิม
- [ ] ทดสอบและเปรียบเทียบกับ dataset ตัวอื่นที่มี ground truth label เป็นผลเฉลย และทดลองจัดทำ label เองแบบ majority vote หลายผู้ประเมินบนชุดข้อมูลที่ไม่มี label (อ.ทัศนวรรณ & อ.สุนีย์)

## Phase 3: Service Rating Engine & Analytics [Prototype / Project 2 Priority]
- [x] ออกแบบสูตรคำนวณคะแนนการบริการเบื้องต้น (Agent Baseline Stability + Customer De-escalation Bonus)
- [x] พัฒนาระบบแบ่งช่วงบทสนทนา 3 ระยะ (Initial, Mid, Final) และวัด Emotion Trajectory
- [x] พัฒนากราฟิกสรุปผล (`evaluate_call_center_real.py` -> `outputs/real_calls/`, โดยย้ายสคริปต์กราฟจำลองเดิมไปไว้ใน `scripts/archive/generate_call_center_graphs.py`):
  - Graph 1: Dual-Track Emotion Timeline (Customer vs Agent)
  - Graph 2: Phase Shift & Trajectory Comparison
  - Graph 3: QA Service Score Card (0–5 ดาว) & Customer Emotion Distribution Pie Chart
- [ ] ทบทวนและสรุป Requirements + ที่มาเหตุผลการคำนวณคะแนนให้ชัดเจนและแน่นขึ้น
- [ ] หางานวิจัย/ข้อมูลทางวิชาการมาสนับสนุนเกณฑ์การวัดผลและให้คะแนนพนักงาน (อ.สุนีย์)
- [ ] ทดลองสูตรให้คะแนนหลายรูปแบบ (แบบ 1 ต้น+ท้าย, แบบ 2 เฉลี่ย/วิเคราะห์ตลอดทั้งสาย) พร้อมทำ Visualization ของคะแนน แสดง Class Distribution และปรับเกณฑ์ Threshold ให้เสถียรยิ่งขึ้น (อ.ทัศนวรรณ & อ.สุนีย์)

## Phase 4: Web Application Prototype & Dashboard [Next Focus]
- [ ] **Backend (FastAPI/Flask) - ธนากร:**
  - [ ] API Endpoint สำหรับอัปโหลดไฟล์เสียงบทสนทนา (.wav, .mp3)
  - [ ] Pipeline Worker: Preprocessing (16kHz Mono) -> Diarization -> Wav2Vec2 Sliding Window -> Rating Engine
  - [ ] API Endpoint ส่งผลลัพธ์ JSON (Timestamps, Valence curve, KPI Scores, Critical Segments)
- [ ] **Frontend & Dashboard (React/HTML5) - ฉัตรมงคล:**
  - [ ] หน้า Upload Call Audio
  - [ ] หน้า Agent Performance Overview (Service Score, Status, Summary Stats)
  - [ ] แดชบอร์ดแสดงผลกราฟเส้นคู่ขนาน (Interactive Dual-Track Emotion Timeline)
  - [ ] เครื่องเล่นเสียงคู่กับกราฟ + Critical Incident Highlighting (คลิกข้ามไปฟังจุดที่อารมณ์หลุดตามช่วงเวลาบนกราฟได้ทันที)

## Phase 5: Documentation & Presentation (Project 2 Schedule)
- [x] จัดทำเอกสารข้อเสนอโครงงาน `CS02D-V1.4` และ `CS02S` และสอบผ่าน Project 1
- [x] ปรึกษาและรับคำแนะนำจากอาจารย์ที่ปรึกษา (ผศ.ดร.วีณาวดี ม่วงอ้น)
- [ ] **2026-12-29**: ส่งคำร้อง + เอกสารสอบ Midway Project 2 (`CS03S/D`)
- [ ] **2027-01-04 – 2027-01-10**: สอบ Midway Project 2 (กลุ่มดอกเข็ม)
- [ ] **2027-03-10**: ส่งคำร้อง + เอกสารสอบ Final Project 2 (`CS04S/D`)
- [ ] **2027-03-15 – 2027-03-21**: สอบ Final Project 2 (กลุ่มดอกเข็ม)
- [ ] **2027-05-03**: วันสุดท้ายส่งเล่มรายงานปริญญานิพนธ์ฉบับสมบูรณ์ (`CS05D`)

## Related Notes
- [[Context|Codebase & Context Map]]
- [[Feedback|Feedback & Next Direction]]
- [[plan|Plan]]