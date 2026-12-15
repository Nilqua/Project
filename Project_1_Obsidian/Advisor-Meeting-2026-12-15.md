# โพยสรุปเข้าพบอาจารย์ที่ปรึกษา (ผศ.ดร.วีณาวดี ม่วงอ้น) — 15 ธ.ค. 2569

> **โครงงาน:** `BSCS69T1-13` — ระบบประเมินประสิทธิภาพการบริการของพนักงานคอลเซนเตอร์ด้วยการวิเคราะห์อารมณ์จากสัญญาณเสียงพูด และการเรียนรู้เชิงลึก  
> **กำหนดการ:** ส่ง `CS03S/D` วันที่ **29 ธ.ค. 2569** (อีก 14 วัน) | สอบ Midway **4–10 ม.ค. 2570** | สอบ Final **15–21 มี.ค. 2570**

---

## 1. สิ่งที่ทำไปแล้ว (ตอบฟีดแบ็กกรรมการสอบ Project 1 ครบทุกข้อ)

1. **งานวิจัยรองรับ + เกณฑ์ Human QA Rubric (ตอบ ผศ.ดร.สุนีย์)**
   - รวบรวมเปเปอร์ตัวจริงตรวจสอบ DOI/PDF แล้ว 9 กลุ่ม (ดู [[References-and-Scoring-Rubric|References & Scoring Rubric]])
   - เกณฑ์ประเมินรายสายจากคน: **Schmitt & Ultes (2015)** (`Interaction Quality 1–5`) คู่กับ **Feng & Devillers (2023)** (`Agent Empathy`, `Agent Engagement`, `Client Satisfaction 0–10`, `Resolution`)
   - ฐานทฤษฎีสูตรคะแนน 3 แบบ: Peak-End (*Kahneman et al., 1993; Verhoef et al., 2004*), Full-Call Average (*Ando et al., 2020; Feng & Devillers, 2023*), และ Hybrid + Alerting (*Lee & Narayanan, 2005*)

2. **สร้างเว็บ Self-Labeling 3 ผู้ประเมิน (ตอบ ผศ.ดร.ทัศนวรรณ & ผศ.ดร.สุนีย์)**
   - พัฒนาเว็บ `ser-labeling` (`kururin.me`) หั่นสายจริง Thai-H2H 15 สายได้ `426` ท่อน (`61.1` นาที) มี Quality Guard บังคับฟัง ≥50% และคำนวณ `Majority Vote`, `Fleiss' Kappa`, `ICC(2,1)`, `Krippendorff's Alpha`, และ `Class Distribution` อัตโนมัติ
   - **สถานะเก็บข้อมูลจริง:** `Top` ครบแล้ว `426/426` ท่อน (`15/15` สาย), `Max` ได้ `125/426` (`4/15` สาย) — เหลือปิดให้ครบ 3 คนจริงภายในสัปดาห์นี้

3. **เตรียม Pipeline รื้อเทรนโมเดล `Wav2Vec2` ใหม่**
   - อัปเกรด `organize_thaiser.py` ให้ใช้ป้าย **`majority_emo`** (ผลโหวตคนฟังจริงแทน `assigned_emo` เพื่อแก้ปัญหาโมเดลเดิมเทไป `Frustrated` บนสายจริง)
   - อัปเกรด `train_wav2vec.py` เพิ่ม **Data Augmentation** จำลองสายโทรศัพท์จริง (`8 kHz` bandpass, Gaussian noise, gain, speed/pitch), โหมดประหยัด VRAM (AMP FP16 + Gradient Checkpointing + Dynamic Padding), และเซฟ Confusion Matrix + Class Distribution

4. **ระบบ EMA Smoothing + สูตรให้คะแนน 3 แบบ + กราฟสรุปรายสาย**
   - เขียนโมดูล `scoring_engine.py` + `evaluate_scoring_15calls.py` ครบทั้ง 3 สูตรบนสเกล `1.0–5.0` เดียวกัน:
     - **สูตร 1 (`S_peak_end`):** ต้น 20% + พีคต่ำสุด + ท้าย 20% + โบนัสคลี่คลาย $\Delta v$ − หักโทษพนักงานอารมณ์ลบ
     - **สูตร 2 (`S_full_avg`):** เฉลี่ย Valence ลูกค้าตลอดสาย (45%) + สัดส่วนเวลาไม่ลบ (30%) + ความนิ่งพนักงาน (25%)
     - **สูตร 3 (`S_hybrid`):** ผสมผสาน (`0.40 Full-Avg + 0.35 Peak-End + 0.25 Agent Composure`) + **Supervisor Flag** อัตโนมัติ + ดึงจุดวิกฤต (`Critical Moments`) ให้กดข้ามไปฟังเสียง
   - ออกแบบ **ภาพสรุปรายสาย 1 หน้า (4 ช่อง)** และกราฟภาพรวม 4 รูป ทดสอบรันผ่านแล้วด้วยข้อมูล mock ชั่วคราว *(แจ้งอาจารย์ให้ชัดว่าเป็น mock ไว้โชว์โครงกราฟ/ระบบ ยังไม่ใช่ผลทดลองจริง)*:
     - `outputs/scoring_eval/single_call_summary_1.png` (เคสติด Flag)
     - `outputs/scoring_eval/single_call_summary_530.png` (เคสผ่านเกณฑ์ / De-escalation)
     - `outputs/scoring_eval/01_formula_comparison_15calls.png` & `02_correlation_scatter_3formulas.png`
     - `outputs/scoring_eval/03_class_distribution.png` & `04_ema_smoothing_comparison.png`

5. **ฝั่ง Web Frontend**
   - ฉัตรมงคล (Top) เริ่มขึ้นโครง React Dashboard แล้ว (`https://github.com/EXTOP18/Vibedesk-website`) เตรียมเชื่อมกับ FastAPI Backend

---

## 2. แผนงาน 2 สัปดาห์ก่อนส่ง `CS03S/D` (15–29 ธ.ค. 2569)

| ช่วงวันที่ | เป้าหมายหลัก |
| :--- | :--- |
| **15–18 ธ.ค.** | ปิดงานติดป้าย 3 คนจริงครบ 15 สาย (ย้ำผู้ประเมินปรับสเกล `Interaction Quality 1–5` ให้สะท้อนความต่างจริง) + รันเทรน `Wav2Vec2 (majority_emo + Augmentation)` |
| **19–22 ธ.ค.** | รันวัดผล 3 ชั้นบนเฉลยจริง: (1) เทียบ SER ก่อน-หลังเทรนใหม่, (2) จูน EMA `alpha`, (3) วัด Spearman $\rho$ / Pearson $r$ / MAE ของทั้ง 3 สูตรเทียบ Human QA |
| **23–27 ธ.ค.** | ขึ้น FastAPI Backend + เชื่อมเว็บ React ของ Top (อัปโหลดเสียง, กราฟ EMA คู่ขนานซิงก์เสียงกดฟังจุดวิกฤต, เทียบ 3 สูตร, ปุ่ม Swap Roles) |
| **28–29 ธ.ค.** | สรุปผลการทดลองและส่งคำร้อง + เอกสาร Midway (`CS03S/D`) |

---

## 3. ประเด็นที่ต้องการปรึกษา / ขอความเห็นอาจารย์วันนี้

1. **สูตรให้คะแนนทั้ง 3 แบบและเกณฑ์วัดผล:** โครงสร้าง `S_peak_end`, `S_full_avg`, `S_hybrid` (พร้อม Supervisor Flag) และการวัดผลด้วย Spearman $\rho$, Pearson $r$, MAE เทียบ Human QA แบบนี้เหมาะสมไหม หรือมีเงื่อนไข/ค่าน้ำหนักจุดไหนที่ควรปรับเพิ่ม
2. **หน้าตากราฟสรุปรายสาย 1 หน้า (4 ช่อง):** การจัดวางการ์ด 3 สูตร + Flag, เส้นคู่ขนาน EMA (เส้นทึบตอนพูด/เส้นประจางช่วงเงียบ + แถบแดงจุดวิกฤต), แท่ง Phase 3 ช่วง, และ Class Distribution อ่านเข้าใจง่ายและตอบคอมเมนต์กรรมการครบหรือยัง
3. **ขอบเขตงานรอบ Midway (`29 ธ.ค.`) vs. Final (`15–21 มี.ค.`):** รอบ Midway ขอโฟกัส Vertical Slice ครบทั้ง 4 แกน (ผลติดป้าย 3 คน + โมเดลใหม่ + เทียบ 3 สูตร + เว็บต้นแบบวิเคราะห์รายสาย) ส่วนคะแนนสะสมรายพนักงานหลายสาย / ขัดเกลา UI / แผนเสริมชุดข้อมูลอังกฤษยกไปรอบ Final อาจารย์เห็นชอบตามนี้ไหม
