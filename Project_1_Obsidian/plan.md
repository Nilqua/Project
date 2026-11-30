# แผนงานโครงการ: ระบบ AI วิเคราะห์คุณภาพการทำงานของพนักงาน Call Center

> **Thai Call Center Speech Analytics System**
> ระบบใช้ Speech Emotion Recognition + Speaker Diarization เพื่อวิเคราะห์ Interaction ระหว่าง Customer กับ Agent และประเมินคุณภาพการรับสายของ Agent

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
- [x] พล็อต Dual-Track Emotion Timeline & KPI Dashboard (`generate_call_center_graphs.py`)
- [ ] ทำ Role Assignment อัตโนมัติ (ระบุ Agent vs Customer จากบทสนทนาบน Mono Audio)
- [ ] ทดสอบและวัดผลเพิ่มบนชุดข้อมูลที่มี ground truth label ชัดเจน (ตามข้อเสนอแนะกรรมการ)

### Phase 3 — ประเมินคุณภาพการทำงาน (Performance Analytics & Scoring Validation)
**สถานะ:** มี Prototype แล้ว / กำลังปรับเกณฑ์ให้แน่นขึ้นใน Project 2
**เป้าหมาย:** แปลงความเปลี่ยนแปลงทางอารมณ์ให้เป็น Performance Score ของพนักงานอย่างมีหลักวิชาการรองรับ
- [x] กำหนดสูตร Prototype เบื้องต้น (Agent Baseline Stability + Customer De-escalation Bonus)
- [ ] ทบทวนและสรุป Requirements + Business Logic ของ Scoring Engine ให้ชัดเจน
- [ ] หางานวิจัย/มาตรฐาน QA รองรับเกณฑ์การวัดผลและการให้คะแนนพนักงาน
- [ ] ทดลองสูตรให้คะแนนหลายรูปแบบ เปรียบเทียบผลลัพธ์ และแสดง Class Distribution

### Phase 4 — พัฒนาระบบแสดงผล (Web App)
**สถานะ:** รอดำเนินการ (Next Focus — Project 2)
**เป้าหมาย:** สร้าง UI สำหรับผู้ใช้งานจริง (Dashboard)
- [ ] พัฒนาหน้า Dashboard ให้อัปโหลดไฟล์เสียง (Upload Call)
- [ ] แสดงผลลัพธ์จากการวิเคราะห์ทั้งหมดในหน้าเดียว (Emotion Timeline คู่ขนาน + Performance Score + Summary)
- [ ] แสดงเสียงสนทนาคู่กับกราฟให้กดฟังเทียบช่วงเวลา/จุดวิกฤตได้ (ตามข้อเสนอแนะกรรมการ)

## Related Notes
- [[Context|Codebase & Context Map]]
- [[Feedback|Feedback & Next Direction]]
- [[Todo|Todo]]
