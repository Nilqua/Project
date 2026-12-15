# แผนงานโครงการ: ระบบ AI วิเคราะห์คุณภาพการทำงานของพนักงาน Call Center

> **ระบบวิเคราะห์อารมณ์และประเมินคุณภาพสายสนทนา Call Center ภาษาไทย**
> ใช้ Speech Emotion Recognition + Speaker Diarization วิเคราะห์ปฏิสัมพันธ์ระหว่างลูกค้ากับพนักงานตลอดสาย เพื่อประเมินคุณภาพการให้บริการ
> **สถานะปัจจุบัน (2026-11-30):** Project 1 ผ่านแล้ว (2026-09-21) → เริ่ม **Project 2** (ส่ง `CS03S/D` วันที่ `2026-12-29` | สอบ Midway `2027-01-04–10` | สอบ Final `2027-03-15–21`)

## ภาพรวมสถาปัตยกรรม (Architecture Overview)

```text
                 Call Center Audio
                        │
                        ▼
                Speaker Diarization
                        │
                 ┌──────┴──────┐
                 ▼             ▼
              Customer       Agent
                 │             │
                 ▼             ▼
             Emotion Model  Emotion Model
                 │             │
                 └──────┬──────┘
                        ▼
                Emotion Timeline
                        │
                        ▼
                Conversation Analysis
                        │
                        ▼
                Agent Performance
                        │
                        ▼
                  Web Dashboard
```

---

## ลำดับการทำงาน (Phases)

### Phase 1 — สร้าง “หู” ให้ AI (Speech Emotion Recognition)
**สถานะ:** เสร็จสิ้น (Completed — Project 1)
**เป้าหมาย:** สร้างโมเดลฟังภาษาไทยแล้วจับอารมณ์ได้จริง โดยยังไม่สนใจว่าเป็นใครพูด
- [x] หา Dataset และจัดกลุ่ม (ใช้ชุดข้อมูล ThaiSER)
- [x] เลือก Emotion labels (Neutral, Happy, Sad, Angry, Frustrated)
- [x] ทำ Baseline (สร้างทั้ง CNN และ Fine-tune pretrained `airesearch/wav2vec2-large-xlsr-53-th` ได้ความแม่นยำสูงสุด `78.42%`)
- [x] สร้างสคริปต์ตรวจจับอารมณ์และการวาดกราฟตัดแบ่งเวลา (`use_graph.py`)

### Phase 2 — เอา “หู” ไปฟังสาย Call Center (Call Analysis Pipeline)
**สถานะ:** ดำเนินการแล้วส่วนใหญ่ / รอต่อยอด Project 2 (In Progress)
**เป้าหมาย:** นำเสียงสนทนาจริงมาวิเคราะห์แยกว่า "ใครพูดตอนไหน" และจับคู่ความสัมพันธ์ของอารมณ์
- [x] ติดตั้งระบบ Speaker Diarization (`pyannote.audio 3.1`) เพื่อแยก Speaker 1 และ Speaker 2
- [x] นำช่วงเสียงของแต่ละคน (Sliding Window `4.0s`, Hop `1.0s`) เข้า Emotion Model เพื่อวิเคราะห์อารมณ์แบบเจาะจงบุคคล (`evaluate_call_center_real.py`)
- [x] พล็อต Dual-Track Emotion Timeline & KPI Dashboard (`evaluate_call_center_real.py` -> `outputs/real_calls/`)
- [ ] ทำ Role Assignment อัตโนมัติ (ระบุ Agent vs Customer จากบทสนทนาบน Mono Audio)
- [ ] ทดลองใช้ EMA smoothing บนเส้นอารมณ์ และปรับปรุงการแสดงผลจากโมเดล `Wav2Vec2 (Both)`
- [ ] ทดสอบและวัดผลเพิ่มบนชุดข้อมูลที่มี ground truth label ชัดเจน และจัดทำ label เองแบบ majority vote หลายผู้ประเมิน (ตามข้อเสนอแนะกรรมการ)
- [ ] สรุปผลเชิงประจักษ์ว่าโมเดล AI ที่เทรนจาก `ThaiSER` สามารถนำไปใช้กับเสียง Call Center จริง (`Thai-H2H`) ได้จริงแค่ไหน (เทียบก่อน-หลัง `majority_emo` + Augmentation — รอผล label จริงครบ 3 คน)

### Phase 3 — ประเมินคุณภาพการทำงาน (Performance Analytics & Scoring Validation)
**สถานะ:** มี Prototype แล้ว / ปรับแนวคิดสูตรใหม่หลังเข้าพบอาจารย์ (`2026-12-15`) — รอผลโหวตจริง 3 คนก่อนลงมือแก้โค้ดและจูนค่าน้ำหนัก
**เป้าหมาย:** แปลงความเปลี่ยนแปลงทางอารมณ์ให้เป็น Performance Score ที่เรียบง่าย อธิบายได้ชัด และมีหลักวิชาการรองรับ
- [x] กำหนดสูตร Prototype เบื้องต้น (Agent Baseline Stability + Customer De-escalation Bonus)
- [x] ทบทวนและสรุป Requirements + รวบรวมงานวิจัย/เกณฑ์ Human QA Rubric (เก็บ PDF ตัวเต็มแล้ว 7 ฉบับ)
- [ ] **ออกแบบและเทียบสูตรให้คะแนน 3 แนวทางใหม่ (หลังเก็บผลโหวตจริงครบ 3 คน):**
  1. **Equal Average:** เฉลี่ย 3 ช่วงเท่ากัน (`1/3, 1/3, 1/3`) เป็น Baseline
  2. **3-Phase Weighted (CV Tuned):** แบ่ง ต้น/กลาง/ท้าย แล้วจูน Weight `(w1, w2, w3)` ด้วย Cross-Validation จากข้อมูลจริง 15 สาย (เทียบกับตัวอย่าง `(0.2, 0.3, 0.5)`)
  3. **Scenario Rubric (BARS):** จับคู่รูปแบบอารมณ์ลูกค้า 3 ช่วงเข้า 6 สถานการณ์บริการหลัก + กฎหักคะแนน/ติด Flag จากความนิ่งของพนักงาน
- [ ] รันวัดผลเทียบทั้ง 3 แนวทางกับ Human QA (Spearman $\rho$, Pearson $r$, MAE) พร้อมทำ Score Visualization และ Class Distribution

### Phase 4 — พัฒนาระบบแสดงผล (Web App)
**สถานะ:** รอดำเนินการ (Next Focus — Project 2)
**เป้าหมาย:** สร้าง UI สำหรับผู้ใช้งานจริง (Dashboard)
- [ ] พัฒนาหน้า Dashboard ให้อัปโหลดไฟล์เสียง (Upload Call)
- [ ] แสดงผลลัพธ์จากการวิเคราะห์ทั้งหมดในหน้าเดียว (Emotion Timeline คู่ขนาน + Performance Score + Summary)
- [ ] แสดงเสียงสนทนาคู่กับกราฟให้กดฟังเทียบช่วงเวลา/จุดวิกฤตได้ (ตามข้อเสนอแนะกรรมการ)

## บันทึกที่เกี่ยวข้อง
- [[Requirements|ข้อกำหนดและขอบเขต Project 2]]
- [[Context|โครงสร้างโค้ดและบริบทโครงงาน]]
- [[Feedback|ฟีดแบ็กกรรมการและทิศทาง Project 2]]
- [[Todo|รายการงาน (Todo)]]
