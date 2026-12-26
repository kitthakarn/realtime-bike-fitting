# ระบบวัดและวิเคราะห์มุมท่าทางการปั่นจักรยานแบบเรียลไทม์

**Development of a Real-Time Cycling Posture Angle Measurement and Analysis System Using Artificial Intelligence and Biomechanical Principles**

โครงงานระยะ 8 เดือน ใช้กล้องเดียววัดมุมท่าปั่นแบบเรียลไทม์ ประเมินคุณภาพท่าตามโหมดการปั่น และแนะนำการปรับท่าหรือความสูงเบาะ

> สถานะ: มีต้นแบบวัดมุม 3 มุม มีการเติมช่วงที่ขาดและลดสัญญาณรบกวนเบื้องต้น และแบ่งรอบปั่นจากมุมเข่า ยังไม่มีการประเมินท่า และ Dashboard

## หน้าเว็บและการบันทึกเซสชัน

```powershell
.\.venv-yolo\Scripts\python app.py
```

แล้วเปิด http://127.0.0.1:8000 (ใช้ได้เฉพาะในเครื่องที่รันโปรแกรม)

1. สร้างบัญชีที่เมนู "เข้าสู่ระบบ"
2. หน้าปั่นสด เลือกแหล่งภาพ (เว็บแคมหรือคลิปใน `data/clips/own` และ `data/clips/samples`) ด้าน โหมด และสีสติกเกอร์ แล้วกด "เริ่มเซสชัน"
3. กด "จบและบันทึก" แล้วดูผลและการเปลี่ยนแปลงเทียบครั้งก่อนที่หน้า "ประวัติเซสชัน"

ข้อมูลเก็บที่ `data/sessions/pedalfit.db` เฉพาะค่าสรุป ไม่เก็บภาพหรือวิดีโอ รหัสผ่านเก็บแบบแฮช
ก่อนบันทึกข้อมูลของผู้ปั่นคนอื่นต้องได้รับความยินยอมก่อน

## งานช่วงปัจจุบัน: หาข้อต่อด้วย YOLO Pose

กล้อง/คลิป → YOLO Pose → Skeleton 6 ข้อต่อบนจอ → บันทึกพิกัดและความเชื่อมั่นลง CSV (ติดตั้ง `.venv-yolo` ตามหัวข้อ YOLO ด้านล่าง)

```powershell
.\.venv-yolo\Scripts\python detect.py --source 0 --side left
```

ประเมินกับ dataset 480 เฟรม:

```powershell
.\.venv-yolo\Scripts\python evaluate_detection.py --model models/yolo26n-pose.pt
```

ผล `yolo26n-pose` บนเสือหมอบและเสือภูเขาใน dataset (360 เฟรม) ความเร็ววัดบน CPU กับคลิปตัวอย่าง 2 คลิปแบบไม่เปิดหน้าต่าง:

| `--imgsz` | พบครบ 6 ข้อต่อ | PCK@0.1 | PCK@0.2 | FPS |
|---|---|---|---|---|
| 640 | 99.7% | 74.4% | 98.1% | 12–17 |
| 480 | 100% | 75.1% | 98.9% | 21–27 |
| 320 | 100% | 67.1% | 97.4% | 33–41 |

PCK@0.1 คือสัดส่วนจุดที่ห่างจากจุดที่คนกำกับไม่เกิน 10% ของความยาวลำตัว (ไหล่–สะโพก)

โครงสร้างโฟลเดอร์ข้อมูลดูที่ [data/README.md](data/README.md)

## การใช้งานต้นแบบ

ติดตั้ง (รันในโฟลเดอร์โปรเจ็ค):

```powershell
python -m pip install -r requirements.txt
```

ดาวน์โหลดโมเดล MediaPipe:

```powershell
New-Item -ItemType Directory -Force models; Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task -OutFile models/pose_landmarker_full.task
```

วัดจากเว็บแคม (กด `q` เพื่อออก) หรือใส่พาธคลิปแทน `0`:

```powershell
python measure.py --source 0 --side left
```

หน้าจอแสดง Skeleton ตัวเลขมุมข้างข้อต่อ กราฟมุมเข่า และคำเตือน ค่าบนจอผ่านตัวกรอง Savitzky–Golay (ช้ากว่าภาพราว 3 เฟรม) ส่วน CSV เก็บค่าดิบ มุมบนขวาแสดงมุมเข่าเหยียดสุดและงอสุดของรอบปั่นล่าสุด พร้อมค่าเฉลี่ย 5 รอบ (เป็นมุมภายใน 180° คือเหยียดตรง)

ดูการเทียบกับ dataset บนจอทีละภาพ (`space` หยุดชั่วคราว, `q` ออก):

```powershell
python evaluate.py --show
```

ลองใช้ YOLO Pose แทน MediaPipe (Ultralytics เป็นสัญญาอนุญาต AGPL-3.0) ติดตั้งแยกอีก environment:

```powershell
python -m venv .venv-yolo; .\.venv-yolo\Scripts\python -m pip install ultralytics==8.4.225
```

```powershell
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt -OutFile models/yolo26n-pose.pt
```

```powershell
.\.venv-yolo\Scripts\python measure.py --source 0 --side left --model models/yolo26n-pose.pt
```

### เส้น Skeleton และวิดีโอผลลัพธ์

เส้นบนจอผ่านตัวกรองตามเวลา (`bikefit/smoothing.py`) ภาพที่แสดงจึงช้ากว่าล่าสุด 3 เฟรม และ YOLO จะตามคนเดิมข้ามเฟรมเมื่อในภาพมีหลายคน ตัวกรองไม่เปลี่ยนค่าใน CSV

เครื่องที่ประมวลผลช้ากว่าคลิปจะเห็นภาพสดเป็นสโลว์และสะดุด ใช้ `--save` เพื่อบันทึกวิดีโอที่เล่นได้ลื่น:

```powershell
.\.venv-yolo\Scripts\python measure.py --source data\clips\own\test3.mp4 --side right --model models\yolo26m-pose.pt --no-window --save data\sessions\video\test3.mp4
```

### โหมดการปั่น

เลือกด้วย `--mode` ค่าเริ่มต้นคือ `comfort` เสือหมอบมี 3 โหมด เสือภูเขามีโหมดเดียว

| เกณฑ์ | `comfort` | `medium` | `aero` | `mtb` |
|---|---|---|---|---|
| มือ | จับฮู้ด | จับฮู้ด | วางแขนบนแฮนด์แอโร่ | แฮนด์ตรง |
| เข่าเหยียดสุด | 140–155° | 145–155° | 145–155° | 140–150° |
| ข้อศอก | 150–165° | 150–165° | ไม่ตัดสิน | ไม่ตัดสิน |
| ลำตัวเทียบแนวราบ | ไม่ตัดสิน | 30–45° | 10–30° | ไม่ตัดสิน |
| ต้นแขนเทียบลำตัว | ไม่ตัดสิน | ไม่ตัดสิน | 75–100° | ไม่ตัดสิน |
| ระยะเตือนสีเหลือง | 5° | 3° | 3° | 5° |

```powershell
.\.venv-yolo\Scripts\python measure.py --source data\clips\own\test3.mp4 --side right --model models\yolo26n-pose.pt --mode medium
```

มุมลำตัววัดจากเส้นสะโพก–ไหล่ กล้องต้องตั้งได้ระดับ ค่าแก้มุมเข่าสอบเทียบจากเสือหมอบเท่านั้น ที่มาของช่วงมุมอยู่ใน `docs/ergonomics-road-reference.md`

### ใช้สติกเกอร์บนข้อต่อ

ติดสติกเกอร์สีสด (ราว 2–3 ซม.) ที่ไหล่ ข้อศอก ข้อมือ สะโพก เข่า และตาตุ่ม แล้วเพิ่ม `--markers blue` ระบบใช้โมเดลหาบริเวณข้อต่อ แล้วใช้ตำแหน่งสติกเกอร์แทน ข้อต่อที่ไม่มีสติกเกอร์ใช้จุดของโมเดลตามเดิม

```powershell
.\.venv-yolo\Scripts\python measure.py --source data\clips\own\test3.mp4 --side right --model models\yolo26n-pose.pt --markers blue
```

- เลือกได้ `blue`, `green`, `pink` ทดสอบกับคลิปจริงเฉพาะ `blue`
- เสื้อผ้าและฉากหลังไม่ควรมีสีเดียวกับสติกเกอร์
- เมื่อเจอสติกเกอร์ที่เข่า จะไม่หักค่าแก้มุมเข่า เพราะค่านั้นสอบเทียบจากจุดของโมเดล ถ้าไม่เจอยังหักตามเดิม

### ค่าแก้มุมเข่า

ทุกโมเดลอ่านมุมเข่าสูงกว่าจุดที่คนกำกับ `measure.py` จึงหักค่าเอนเอียงของโมเดลนั้นบนจอให้อัตโนมัติ (ดู `bikefit/calibration.py`) ส่วน CSV เก็บค่าดิบ ใช้ `--knee-offset 0` ถ้าต้องการค่าดิบบนจอ

ผลเมื่อคำนวณค่าแก้จากคลิปอื่นแล้ววัดกับคลิปที่เว้นไว้ (เสือหมอบ 13 คลิป):

| โมเดล | MAE มุมเข่า เดิม → หลังแก้ | MAE เข่าเหยียดสุดต่อคลิป เดิม → หลังแก้ |
|---|---|---|
| yolo26m-pose | 11.0° → 3.9° | 10.7° → 3.8° |
| yolo26n-pose | 13.4° → 6.5° | 17.2° → 6.8° |

การวัดที่ต้องการความแม่นยำ ให้อัดคลิปแล้วรันด้วย `--model models/yolo26m-pose.pt` (ช้า แต่ประมวลผลครบทุกเฟรม) ค่าแก้นี้อ้างอิงคนกำกับ ยังไม่ได้สอบเทียบกับโกนิโอมิเตอร์

พล็อตกราฟจากไฟล์ CSV ใน `data/sessions/measure/`:

```powershell
python plot_session.py data/sessions/measure/<ชื่อไฟล์>.csv
```

เทียบกับ [dataset 480 เฟรม](https://zenodo.org/records/20800829) (Vella & Guillaumier, CC BY 4.0) โดยวางไฟล์ไว้ที่ `data/datasets/zenodo-20800829/` และแตก `images.zip` ลงในโฟลเดอร์ `images/`:

```powershell
python evaluate.py
```

## ขอบเขต

- จักรยานเสือหมอบบนเทรนเนอร์ (จำลองทางราบ) เป็นหลัก ส่วนเสือภูเขาจะทำหลังจากเสือหมอบเสร็จ โดยแยกเกณฑ์มุมและข้อมูลฝึกตามประเภทจักรยาน
- เว็บแคมหรือกล้อง USB ตัวเดียว ภาพ 2D ถ่ายด้านซ้ายและขวาทีละด้าน
- วัดมุมเข่า มุมข้อศอก และมุมต้นแขนเทียบลำตัว
- โหมดปั่นสบาย และปั่นจริงจัง/แข่งขัน
- ประเมินท่า 3 ระดับ: ดี / ปานกลาง / ปรับปรุง
- บันทึก Session ดูย้อนหลัง และส่งออก CSV

ระบบให้คำแนะนำเบื้องต้นเท่านั้น ไม่ใช่การวินิจฉัยทางการแพทย์

## สถาปัตยกรรมที่เสนอ

กล้อง → OpenCV → Pose Estimation (MediaPipe / YOLO) → คัดกรองเฟรม → คำนวณมุม (NumPy) → ประเมินท่า (LSTM / GRU เทียบกับ Random Forest) → Dashboard (Streamlit / Plotly) → SQLite และ CSV

## เป้าหมายที่เสนอ

| ตัวชี้วัด | เป้าหมาย |
|---|---|
| ค่าคลาดเคลื่อนเฉลี่ยของมุม (MAE) | ≤ 5° |
| ความเร็ว | ≥ 30 FPS |
| ความหน่วง | ≤ 200 ms |
| ร้อยละของเฟรมที่ใช้ได้ | ≥ 90% |
| Accuracy ของโมเดล (ทดสอบกับผู้ปั่นนอกชุดฝึก) | ≥ 80% |

## แผนดำเนินงาน

| เดือน | งานหลัก |
|---|---|
| 1–2 | ศึกษางานวิจัย กำหนดเกณฑ์มุม ออกแบบระบบ |
| 2–3 | กล้อง, Pose Estimation, คำนวณมุม |
| 3–5 | เก็บข้อมูล ติดป้ายกำกับ พัฒนา Dashboard |
| 5–6 | ฝึกและเปรียบเทียบโมเดล รวมระบบ |
| 7 | ทดสอบความแม่นยำ ความเร็ว และเงื่อนไขต่าง ๆ |
| 8 | ปรับปรุง จัดทำคู่มือ รายงาน และนำเสนอ |
