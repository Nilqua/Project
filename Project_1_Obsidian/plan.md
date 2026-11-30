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

### Phase 3 — ประเมินคุณภาพการทำงาน (Performance Analytics & Scoring Validation)
**สถานะ:** มี Prototype แล้ว / กำลังปรับเกณฑ์ให้แน่นขึ้นใน Project 2
**เป้าหมาย:** แปลงความเปลี่ยนแปลงทางอารมณ์ให้เป็น Performance Score ของพนักงานอย่างมีหลักวิชาการรองรับ
- [x] กำหนดสูตร Prototype เบื้องต้น (Agent Baseline Stability + Customer De-escalation Bonus)
- [ ] ทบทวนและสรุป Requirements + Business Logic ของ Scoring Engine ให้ชัดเจน
- [ ] หางานวิจัย/มาตรฐาน QA รองรับเกณฑ์การวัดผลและการให้คะแนนพนักงาน
- [ ] ทดลองสูตรให้คะแนนหลายรูปแบบ (แบบ 1 ต้น+ท้าย vs แบบ 2 เฉลี่ย/วิเคราะห์ตลอดทั้งสาย) พร้อมทำ Score Visualization และแสดง Class Distribution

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
