# งานวิจัยอ้างอิง เกณฑ์ Human QA Rubric และสูตรให้คะแนน 3 แบบ

> **บทบาทในโครงงาน:** รวมเอกสารอ้างอิงวิชาการตัวจริงที่ตรวจสอบ DOI/URL แล้ว เพื่อใช้สนับสนุน **เกณฑ์ประเมินคุณภาพบริการ (Human QA Rubric)** สำหรับเว็บติดป้าย และ **สูตรคำนวณคะแนนบริการทั้ง 3 รูปแบบ** (ตอบข้อเสนอแนะของ ผศ.ดร.สุนีย์ และ ผศ.ดร.ทัศนวรรณ)

---

## 1. รายการงานวิจัยวิชาการอ้างอิง (8 กลุ่มหลัก)

### กลุ่มที่ 1: ฐานทฤษฎีอารมณ์ต่อเนื่องและการวิเคราะห์เสียง Call Center
1. **Russell, J. A. (1980).** *A circumplex model of affect.* Journal of Personality and Social Psychology, 39(6), 1161–1178.
   - **DOI:** `https://doi.org/10.1037/h0077714`
   - **การใช้ในโครงงาน:** ฐานทฤษฎีมิติความพึงพอใจ (**Valence**) สำหรับแปลง Softmax Probability ของอารมณ์ 5 คลาสให้เป็นคะแนนต่อเนื่องตลอดช่วงเวลา
2. **Feng, Y., & Devillers, L. (2023).** *End-to-End Continuous Speech Emotion Recognition in Real-life Customer Service Call Center Conversations.* IEEE ACIIW 2023 (`arXiv:2310.02281`). *(โหลด PDF ไว้แล้วที่ `Files/References/Feng_Devillers_2023_Continuous_SER_CallCenter_arXiv2310.02281.pdf`)*
   - **DOI:** `https://doi.org/10.1109/ACIIW59127.2023.10388120` | `https://arxiv.org/abs/2310.02281`
   - **การใช้ในโครงงาน:** ฐานการติดตามเส้น **Valence Trajectory** ต่อเนื่องตลอดสายสนทนา Call Center จริง (*CusEmo*) และผลกระทบของ Empathy จากพนักงาน
3. **Martín-Doñas, J. M., López Zorrilla, A., deVelasco, M., Vasquez-Correa, J. C., Álvarez, A., Torres, M. I., Delgado, P., Lazpiur, A., Romero, B., & Alkorta, I. (2024).** *Speech Emotion Recognition for Call Centers using Self-supervised Models: A Complete Pipeline for Industrial Applications.* Proceedings of ICNLSP 2024. *(โหลด PDF ไว้แล้วที่ `Files/References/MartinDonas_2024_SER_CallCenters_SSL_ICNLSP2024.pdf`)*
   - **URL:** `https://aclanthology.org/2024.icnlsp-1.14/`
   - **การใช้ในโครงงาน:** สนับสนุนสถาปัตยกรรม Self-Supervised Model (`Wav2Vec 2.0`) ในระบบ Call Center จริง และการจับอารมณ์เชิงลบเพื่อประเมินการคลี่คลายสถานการณ์ (**De-escalation**)

### กลุ่มที่ 2: การประเมินความพึงพอใจลูกค้าและอารมณ์ตลอดทั้งสาย (รองรับสูตร 2)
4. **Ando, A., Masumura, R., Kamiyama, H., Kobashikawa, S., Aono, Y., & Toda, T. (2020).** *Customer Satisfaction Estimation in Contact Center Calls Based on a Hierarchical Multi-Task Model.* IEEE/ACM Transactions on Audio, Speech, and Language Processing, 28, 715–728. *(โหลด PDF ไว้แล้วที่ `Files/References/Ando_2020_CSAT_ContactCenter_Hierarchical_TASLP.pdf`)*
   - **DOI:** `https://doi.org/10.1109/TASLP.2020.2966857`
   - **การใช้ในโครงงาน:** รองรับการนำพฤติกรรมเสียงตลอดทั้งสายของ**ทั้งลูกค้าและพนักงาน**มาประมาณค่า Customer Satisfaction (**CSAT**)
5. **Lee, C. M., & Narayanan, S. S. (2005).** *Toward Detecting Emotions in Spoken Dialogs.* IEEE Transactions on Speech and Audio Processing, 13(2), 293–303. *(โหลด PDF ไว้แล้วที่ `Files/References/Lee_Narayanan_2005_Emotions_Spoken_Dialogs_IEEE.pdf`)*
   - **DOI:** `https://doi.org/10.1109/TSA.2004.838534`
   - **การใช้ในโครงงาน:** งานฐานระดับ IEEE เรื่องการตรวจจับอารมณ์เชิงลบในบทสนทนา Call Center เพื่อใช้คัดกรองและแจ้งเตือน QA

### กลุ่มที่ 3: ทฤษฎี Peak-End Rule ในงานบริการและคอลเซนเตอร์ (รองรับสูตร 1)
6. **Kahneman, D., Fredrickson, B. L., Schreiber, C. A., & Redelmeier, D. A. (1993).** *When More Pain Is Preferred to Less: Adding a Better End.* Psychological Science, 4(6), 401–405.
   - **DOI:** `https://doi.org/10.1111/j.1467-9280.1993.tb00589.x`
   **ร่วมกับ Fredrickson, B. L., & Kahneman, D. (1993).** *Duration Neglect in Retrospective Evaluations of Affective Episodes.* Journal of Personality and Social Psychology, 65(1), 45–55.
   - **DOI:** `https://doi.org/10.1037/0022-3514.65.1.45`
   **และ Verhoef, P. C., Antonides, G., & de Hoog, A. N. (2004).** *Service Encounters as a Sequence of Events: The Importance of Peak Experiences.* Journal of Service Research, 7(1), 53–64.
   - **DOI:** `https://doi.org/10.1177/1094670504266137`
   - **การใช้ในโครงงาน:** พิสูจน์ในบริบทสาย Call Center จริงว่าลูกค้าประเมินคุณภาพการบริการจาก **จุดพีคทางอารมณ์ (Peak)** และ **ช่วงปลายของการสนทนา (End)** มากเป็นพิเศษ — ใช้รองรับ **สูตร 1 (ต้น+ท้าย / Peak-End)**

### กลุ่มที่ 4: เกณฑ์ประเมินคุณภาพบทสนทนาและบริการสำหรับผู้ประเมิน (Human QA Rubric)
7. **Schmitt, A., & Ultes, S. (2015).** *Interaction Quality: Assessing the quality of ongoing spoken dialog interaction by experts—And how it relates to user satisfaction.* Speech Communication, 74, 12–36. *(โหลด PDF ไว้แล้วที่ `Files/References/Schmitt_Ultes_2015_Interaction_Quality_SpeechComm.pdf`)*
   - **DOI:** `https://doi.org/10.1016/j.specom.2015.06.003`
   - **การใช้ในโครงงาน:** มาตรฐานสเกล 5 ระดับ (**Interaction Quality: 5–1**) ที่ตีพิมพ์ตรงตัวสำหรับให้ผู้เชี่ยวชาญ/ผู้ประเมินให้คะแนนคุณภาพบทสนทนาเสียง
8. **Parasuraman, A., Zeithaml, V. A., & Berry, L. L. (1988).** *SERVQUAL: A Multiple-Item Scale for Measuring Consumer Perceptions of Service Quality.* Journal of Retailing, 64(1), 12–40 **ร่วมกับ Smith, P. C., & Kendall, L. M. (1963).** *Retranslation of expectations: An approach to the construction of unambiguous anchors for rating scales.* Journal of Applied Psychology, 47(2), 149–155. (`https://doi.org/10.1037/h0047060`)
   - **การใช้ในโครงงาน:** กรอบแนวคิดด้านคุณภาพบริการ (Assurance / Empathy / Responsiveness) และหลักการเขียนสเกลที่มีคำอธิบายระดับชัดเจน (BARS)

### กลุ่มที่ 5: ชุดข้อมูล ThaiSER และการวัดความสอดคล้องของผู้ประเมิน
9. **Wongpithayadisai, J., Chaksangchaichot, C., Sangnark, S., Prakrankamanant, P., Gangwanpongpun, K., Boonpunmongkol, S., Milindasuta, P., Na-Pombejra, D., Nutanong, S., & Chuangsuwanich, E. (2025).** *THAI Speech Emotion Recognition (THAI-SER) corpus.* *(โหลด PDF ไว้แล้วที่ `Files/References/Wongpithayadisai_2025_THAI_SER_Corpus_arXiv2507.09618.pdf`)*
   - **URL:** `https://arxiv.org/abs/2507.09618`
   **ร่วมกับ Fleiss, J. L. (1971).** *Measuring nominal scale agreement among many raters.* Psychological Bulletin, 76(5), 378–382. (`https://doi.org/10.1037/h0031619`)
   **และ Landis, J. R., & Koch, G. G. (1977).** *The measurement of observer agreement for categorical data.* Biometrics, 33(1), 159–174. (`https://doi.org/10.2307/2529310`) *(โหลด PDF ไว้แล้วที่ `Files/References/Landis_Koch_1977_Observer_Agreement_Biometrics.pdf`)*
   - **การใช้ในโครงงาน:** อ้างอิงชุดข้อมูล ThaiSER, ป้าย `majority_emo` และมาตรฐานคำนวณ/แปลผล **`Fleiss' Kappa`** สำหรับงาน Self-Labeling 3 คน

---

## 2. เกณฑ์ Human QA Rubric (อ้างอิงตรงจากเปเปอร์ 100%)

> **หลักการ:** ใช้ตัวแปรและนิยามตามเปเปอร์ **Feng & Devillers (2023, หน้า 3–4)** ควบคู่กับสเกล 5 ระดับมาตรฐาน **Interaction Quality (Schmitt & Ultes, 2015)** โดยไม่เปิดเผยสูตรคะแนนของ AI เพื่อป้องกัน Circular Bias

### 2.1 ตัวแปรประเมินบริบทสายสนทนา — Feng & Devillers (2023, หน้า 3–4, ชุดข้อมูล *CusEmo*)
1. **Agent Empathy (0–10):** ความสามารถของพนักงานในการรับรู้และตอบสนองต่อเจตนาและความรู้สึกของลูกค้า (`0` = น้อยที่สุด, `10` = สูงที่สุด)
2. **Agent Engagement (0–10):** ความตั้งใจ ความกระตือรือร้น และความเต็มใจของพนักงานในการมีส่วนร่วมเพื่อช่วยแก้ปัญหาให้ลูกค้า (`0` = น้อยที่สุด, `10` = สูงที่สุด)
3. **Client Overall Satisfaction (0–10):** ระดับความพึงพอใจโดยรวมของลูกค้าต่อการสนทนาสายนั้น (`0` = น้อยที่สุด, `10` = สูงที่สุด)
4. **Resolution (หมวดหมู่):** ผลการแก้ปัญหาท้ายสาย — `Resolved` (แก้ไขสำเร็จ) / `Unresolved` (ยังแก้ไม่ได้) / `Needs Further Action` (ต้องติดตามหรือดำเนินการต่อ)
- **การวัดความสอดคล้องระหว่างผู้ประเมิน:** ใช้ **ICC (Intraclass Correlation Coefficient)**, **Krippendorff's Alpha** และ **Pearson $r$** สำหรับคะแนนเชิงปริมาณ (0–10 / 1–5) ควบคู่กับ **`Fleiss' Kappa`** สำหรับป้าย 5 อารมณ์รายท่อนพูด

### 2.2 สเกล 5 ระดับมาตรฐาน Interaction Quality (IQ) — Schmitt & Ultes (2015, *Speech Communication*, 74, 12–36)

| ระดับคะแนน | ชื่อระดับมาตรฐานในเปเปอร์ | ความหมายสำหรับผู้ประเมิน (แปลตรงตามบริบทบทสนทนา) |
| :---: | :--- | :--- |
| **5** | **Satisfied** | การสื่อสารราบรื่น บรรลุเป้าหมายได้ดี ผู้ใช้งาน/ลูกค้าพึงพอใจ |
| **4** | **Slightly Unsatisfied** | มีจุดติดขัดเล็กน้อย เข้าใจคลาดเคลื่อนบ้าง หรือล่าช้าเล็กน้อยแต่รับมือได้ |
| **3** | **Unsatisfied** | มีปัญหาหรือความตึงเครียดระดับปานกลาง แก้ปัญหาได้เพียงบางส่วน |
| **2** | **Strongly Unsatisfied** | การสื่อสารสะดุดชัดเจน เกิดปัญหาต่อเนื่อง หรือคลี่คลายความไม่พอใจไม่ได้ |
| **1** | **Extremely Unsatisfied** | การสนทนาล้มเหลวโดยสิ้นเชิง ลูกค้าไม่พอใจรุนแรงจนเกิดความเสียหายต่อการบริการ |

---

## 3. โครงสร้างสูตรให้คะแนนบริการ 3 รูปแบบ (สเกล 1.0–5.0)

กำหนดให้ค่า Valence รายวินาทีหลังเกลี่ยเส้นแล้วคือ $v_c(t) \in [-2, +1]$ (ลูกค้า) และ $v_a(t) \in [-2, +1]$ (พนักงาน) และแปลงให้อยู่ในช่วง $[1.0, 5.0]$ เพื่อนำไปเทียบสหสัมพันธ์ (**Spearman $\rho$**, **Pearson $r$**, และ **MAE**) กับคะแนน Human QA ของทั้ง 15 สาย:

1. **สูตร 1 — แบบต้น+ท้าย (`S_peak_end`: Peak-End & De-escalation)**
   - **ฐานอ้างอิง:** Verhoef et al. (2004), Kahneman et al. (1993)
   - **ตัวแปรหลัก:** วัดค่าเฉลี่ยลูกค้าช่วงต้น 20% ($\bar{v}_{c,\text{init}}$), ค่าจุดพีคเชิงลบต่ำสุด ($\min v_c$), ค่าเฉลี่ยช่วงท้าย 20% ($\bar{v}_{c,\text{final}}$), ทิศทางการคลี่คลายอารมณ์ ($\Delta v = \bar{v}_{c,\text{final}} - \bar{v}_{c,\text{init}}$), และค่าปรับเมื่อพนักงานใช้อารมณ์เชิงลบ
2. **สูตร 2 — แบบเฉลี่ยตลอดทั้งสาย (`S_full_avg`: Full-Call Average & Time-in-State)**
   - **ฐานอ้างอิง:** Ando et al. (2020), Feng & Devillers (2023)
   - **ตัวแปรหลัก:** คำนวณค่าเฉลี่ย Valence ของลูกค้าตลอดทั้งสาย ($\bar{v}_c$) ร่วมกับสัดส่วนเวลาที่ลูกค้าไม่ได้อยู่ในอารมณ์เชิงลบ (Time-in-Non-Negative State) และความสม่ำเสมอทางอารมณ์ตลอดสายของพนักงาน ($\bar{v}_a$ และสัดส่วนหน้าต่าง `Angry`/`Frustrated`) เพื่อให้ปัญหาที่เกิดช่วงกลางสายสะท้อนในคะแนนจริง
3. **สูตร 3 — แบบผสมผสาน (`S_hybrid`: Hybrid Multi-Factor + Supervisor Flag)**
   - **ฐานอ้างอิง:** ผสมแนวคิด Continuous Trajectory (Feng & Devillers, 2023) + Peak-End (Verhoef et al., 2004) + Call Alerting (Lee & Narayanan, 2005)
   - **ตัวแปรหลัก:** ถ่วงน้ำหนักรวมทั้ง **ความนิ่งของพนักงาน** + **ค่าเฉลี่ยตลอดสาย** + **ทิศทาง Peak-End / De-escalation** พร้อมเงื่อนไขติด **Supervisor Flag** อัตโนมัติหากพบช่วงที่พนักงานใช้อารมณ์โกรธหรือลูกค้าดิ่งรุนแรง (ปรับค่าน้ำหนักบน Validation Set และรายงานผลเปรียบเทียบว่าสูตรใดตรงกับผู้ประเมินมากที่สุด)

## บันทึกที่เกี่ยวข้อง
- [[Requirements|ข้อกำหนดและขอบเขต Project 2]]
- [[Labeling-Web-Spec|โครงร่างเว็บติดป้าย (Labeling Web)]]
- [[Context|โครงสร้างโค้ดและบริบทโครงงาน]]
- [[Feedback|ฟีดแบ็กกรรมการและทิศทาง Project 2]]
- [[Todo|รายการงาน (Todo)]]
