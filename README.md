# ระบบวัดและวิเคราะห์มุมท่าทางการปั่นจักรยานแบบเรียลไทม์

**Development of a Real-Time Cycling Posture Angle Measurement and Analysis System Using Artificial Intelligence and Biomechanical Principles**

โครงงานระยะ 8 เดือน ใช้กล้องเดียววัดมุมท่าปั่นแบบเรียลไทม์ ประเมินคุณภาพท่าตามโหมดการปั่น และแนะนำการปรับท่าหรือความสูงเบาะ

> สถานะ: มีต้นแบบวัดมุม 3 มุม มีการเติมช่วงที่ขาดและลดสัญญาณรบกวนเบื้องต้น และแบ่งรอบปั่นจากมุมเข่า ยังไม่มีการประเมินท่า และ Dashboard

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
