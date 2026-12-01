# รายการงานโครงงาน (`BSCS69T1-13`): ระบบวิเคราะห์อารมณ์และประเมินบริการ Call Center

> **สถานะปัจจุบัน (เริ่ม Project 2 — อัปเดต 2026-11-30):** สอบข้อเสนอ **Project 1 ผ่านแล้ว** (2026-09-21) — จัดระเบียบโค้ดเบส ฟีดแบ็ก และล็อก Requirement พร้อมเริ่ม **Project 2** (ส่ง `CS03S/D` 29 ธ.ค. | สอบ Midway 4–10 ม.ค. | สอบ Final 15–21 มี.ค.)

## ระยะที่ 1: ระบบรู้จำอารมณ์จากเสียงพูด (SER) [เสร็จสิ้น]
- [x] ดาวน์โหลดและจัดโครงสร้าง ThaiSER Dataset (5 อารมณ์: Angry, Frustrated, Happy, Neutral, Sad)
- [x] พัฒนา Baseline CNN Model จาก Mel-Spectrogram (`train_cnn.py`)
- [x] Fine-tune Wav2Vec 2.0 (`airesearch/wav2vec2-large-xlsr-53-th`)
- [x] รันการทดลองเปรียบเทียบครบ 6 Configurations (2 โมเดล × 3 subsets) พร้อมบันทึกผล 4 metrics (Acc, Precision, Recall, F1)
- [x] บันทึกตารางสรุปผลลงใน `outputs/experiments/experiment_results_summary.md`

## ระยะที่ 2: การแยกผู้พูดและท่อประมวลผลเสียง [ดำเนินการแล้วบางส่วน / กำลังต่อยอด]
- [x] เตรียมและจัดระเบียบชุดข้อมูลบทสนทนาจริง Thai-H2H Call Center
- [x] เชื่อมต่อ `pyannote.audio 3.1` สำหรับ Speaker Diarization
- [x] พัฒนาเทคนิค Sliding Window (Window 4.0s, Hop 1.0s) พร้อม Batch Inference บน GPU
- [x] สกัดค่า Continuous Valence จาก Softmax Probabilities
- [x] ทดสอบ Pipeline บนไฟล์สนทนาจริง (`call_1`, `call_2`) ใน `evaluate_call_center_real.py`
- [x] จัดระเบียบโครงสร้างโค้ด สคริปต์ และผลลัพธ์สำหรับเริ่ม Project 2 (แยกสคริปต์เก่าเข้า `scripts/archive/`, ลบ hardcoded paths, อัปเดต default checkpoint เป็น `best_wav2vec_both.pt`)
- [x] พัฒนาเว็บแอปช่วยติดป้าย Thai-H2H (`labeling_app/` บน `127.0.0.1:8085`, `ser-labeling.service`, สไตล์ Talmo Monochrome + `matugen` พร้อมระบบ Access Code รายบุคคล, Quality Guard 50%, คำนวณ Fleiss' Kappa/ICC/Alpha และ `teardown.sh`) — หั่นเสียง 15 สายได้ 426 ท่อน
- [ ] พัฒนาระบบ Role Assignment อัตโนมัติ (ตรวจจับท่อนทักทายเปิดสายของ Agent เพื่อระบุตัวตนคู่สนทนาบน Mono Audio)
- [ ] ทดลองใช้ EMA (Exponential Moving Average) เกลี่ยเส้นอารมณ์บน Sliding Window แทน Moving Average เดิม
- [ ] เก็บผลโหวต Majority Vote จากผู้ประเมิน 3 คนบน 15 สายผ่านเว็บติดป้าย + ทดสอบเทียบกับ dataset ตัวอื่นที่มี ground truth label (อ.ทัศนวรรณ & อ.สุนีย์)

## ระยะที่ 3: ระบบคำนวณคะแนนบริการและการวิเคราะห์ [ต้นแบบ / งานหลัก Project 2]
- [x] ออกแบบสูตรคำนวณคะแนนการบริการเบื้องต้น (Agent Baseline Stability + Customer De-escalation Bonus)
- [x] พัฒนาระบบแบ่งช่วงบทสนทนา 3 ระยะ (ต้น, กลาง, ท้าย) และวัดแนวโน้มการเปลี่ยนอารมณ์
- [x] พัฒนากราฟิกสรุปผล (`evaluate_call_center_real.py` -> `outputs/real_calls/`, โดยย้ายสคริปต์กราฟจำลองเดิมไปไว้ใน `scripts/archive/generate_call_center_graphs.py`):
  - กราฟ 1: ไทม์ไลน์อารมณ์คู่ขนาน (ลูกค้าเทียบพนักงาน)
  - กราฟ 2: เปรียบเทียบอารมณ์รายช่วง (ต้น / กลาง / ท้าย)
  - กราฟ 3: บัตรคะแนนคุณภาพบริการ (0–5 ดาว) และสัดส่วนอารมณ์ลูกค้า
- [x] ทบทวนและสรุป Requirements ให้ชัดเจนและแน่นขึ้น (ล็อก Spec ภาษาไทยแล้วใน [[Requirements|ข้อกำหนด Project 2]] — เหลือหา Paper ตัวจริงมารองรับสูตรคะแนน)
- [x] หางานวิจัย/ข้อมูลทางวิชาการมาสนับสนุนเกณฑ์การวัดผลและให้คะแนนพนักงาน + ล็อก Human QA Rubric (อ.สุนีย์) — *(ล็อกเกณฑ์อ้างอิงตรงจาก Feng & Devillers 2023 และ Schmitt & Ultes 2015 พร้อมโหลด PDF Open-Access แล้วใน [[References-and-Scoring-Rubric|งานวิจัยอ้างอิงและเกณฑ์ Rubric]])*
- [ ] ทดลองสูตรให้คะแนนหลายรูปแบบ (แบบ 1 ต้น+ท้าย, แบบ 2 เฉลี่ย/วิเคราะห์ตลอดทั้งสาย, แบบ 3 ผสมผสาน) พร้อมทำ Visualization ของคะแนน แสดง Class Distribution และปรับเกณฑ์ Threshold ให้เสถียรยิ่งขึ้น (อ.ทัศนวรรณ & อ.สุนีย์)

## ระยะที่ 4: เว็บแอปพลิเคชันต้นแบบและแดชบอร์ด [โฟกัสถัดไป]
- [ ] **ฝั่ง Backend (FastAPI + SQLite) - ธนากร:**
  - [ ] API Endpoint สำหรับอัปโหลดไฟล์เสียงบทสนทนา (.wav, .mp3, .flac, .m4a) พร้อมคิวงานแบบ Async Polling
  - [ ] Pipeline Worker: เตรียมเสียง 16kHz → เลือกเส้นทาง Stereo/Mono (Diarization + Role Assignment) → Wav2Vec2 Sliding Window + EMA → Rating Engine
  - [ ] API Endpoint ส่งผลลัพธ์ JSON (Timestamps, เส้น Valence Raw/MA/EMA, คะแนน 3 สูตร, Class Distribution, จุดวิกฤต) + HTTP Range Audio Stream + Swap Roles
- [ ] **ฝั่ง Frontend & Dashboard (React) - ฉัตรมงคล:**
  - [ ] หน้าอัปโหลดเสียงสนทนา (รองรับ Stereo/Mono และตัวเลือก Force-Mono)
  - [ ] หน้าภาพรวมคะแนนและเทียบสูตร 3 แบบ (พร้อม Class Distribution และปุ่ม Swap Roles)
  - [ ] แดชบอร์ดแสดงผลกราฟเส้นคู่ขนาน (Interactive Dual-Track Emotion Timeline สลับ Raw/MA/EMA)
  - [ ] เครื่องเล่นเสียงซิงก์กับกราฟ + ไฮไลต์จุดวิกฤต (คลิกข้ามไปฟังช่วงเวลาที่อารมณ์หลุดบนกราฟได้ทันที)

## ระยะที่ 5: เอกสารและกำหนดการสอบ Project 2
- [x] จัดทำเอกสารข้อเสนอโครงงาน `CS02D-V1.4` และ `CS02S` และสอบผ่าน Project 1
- [x] ปรึกษาและรับคำแนะนำจากอาจารย์ที่ปรึกษา (ผศ.ดร.วีณาวดี ม่วงอ้น)
- [ ] **2026-12-29**: ส่งคำร้อง + เอกสารสอบ Midway Project 2 (`CS03S/D`)
- [ ] **2027-01-04 – 2027-01-10**: สอบ Midway Project 2 (กลุ่มดอกเข็ม)
- [ ] **2027-03-10**: ส่งคำร้อง + เอกสารสอบ Final Project 2 (`CS04S/D`)
- [ ] **2027-03-15 – 2027-03-21**: สอบ Final Project 2 (กลุ่มดอกเข็ม)
- [ ] **2027-05-03**: วันสุดท้ายส่งเล่มรายงานปริญญานิพนธ์ฉบับสมบูรณ์ (`CS05D`)

## บันทึกที่เกี่ยวข้อง
- [[Requirements|ข้อกำหนดและขอบเขต Project 2]]
- [[References-and-Scoring-Rubric|งานวิจัยอ้างอิงและเกณฑ์ Rubric]]
- [[Labeling-Web-Spec|โครงร่างเว็บติดป้าย (Labeling Web)]]
- [[Context|โครงสร้างโค้ดและบริบทโครงงาน]]
- [[Feedback|ฟีดแบ็กกรรมการและทิศทาง Project 2]]
- [[plan|แผนงานโครงการ]]