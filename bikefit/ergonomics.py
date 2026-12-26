"""ช่วงมุมตามหลักการยศาสตร์ของเสือหมอบ 3 โหมด และเสือภูเขา (มุมภายใน 180 = เหยียดตรง)

ที่มาและข้อจำกัดอยู่ใน docs/ergonomics-road-reference.md ตัวเลขเป็นจุดเริ่มต้นสำหรับปรับท่านั่ง
ไม่ใช่เกณฑ์ผ่าน/ไม่ผ่าน และต้องให้ผู้เชี่ยวชาญตรวจก่อนใช้จริง
"""

COMFORT, MEDIUM, AERO, MTB = "comfort", "medium", "aero", "mtb"
# ช่วงที่ยอมรับ (ต่ำสุด, สูงสุด) ของมุมภายใน ส่วน torso คือมุมลำตัวเทียบแนวราบ
RANGES = {
    COMFORT: {  # เสือหมอบ ปั่นสบาย/ออกกำลังกาย
        "knee": (140.0, 155.0),   # เข่าเหยียดสุดที่จุดล่างสุดของรอบ = งอ 25-40 องศา
        "elbow": (150.0, 165.0),  # มือจับที่ฮู้ด แขนงอ 15-30 องศา (Burt 2014; Swift & Vogel 2015)
    },
    MEDIUM: {  # เสือหมอบ จริงจังขึ้น มือจับที่ฮู้ด ก้มต่ำลง
        "knee": (145.0, 155.0),   # งอ 25-35 องศา (Holmes et al. 1994; Peveler; Bini et al. 2011)
        "elbow": (150.0, 165.0),  # ยังไม่มีแหล่งอ้างอิงแยกสำหรับโหมดนี้ ใช้ช่วงเดียวกับ comfort
        "torso": (30.0, 45.0),    # ก้มตัวลดแรงต้านลม (Pruitt & Matheny 2006; Burt 2014)
    },
    AERO: {  # เสือหมอบ วางแขนบนแฮนด์แอโร่ ไม่ตัดสินข้อศอกเพราะยังไม่มีช่วงอ้างอิง
        "knee": (145.0, 155.0),     # เหมือนโหมด medium
        "torso": (10.0, 30.0),      # คู่มือ Velogic และ FitInspector (ไม่ใช่งานวิจัย)
        "shoulder": (75.0, 100.0),  # ต้นแขนเทียบลำตัว จากคู่มือ Velogic
    },
    MTB: {  # เสือภูเขา มีแบบเดียว ตัดสินเฉพาะเข่า มุมอื่นยังไม่มีช่วงอ้างอิงที่ยืนยันแล้ว
        "knee": (140.0, 150.0),  # งอ 30-40 องศา (Swift & Vogel 2015 หน้า 100)
    },
}
# นอกช่วงไม่เกินค่านี้ = เตือน (เหลือง) ไกลกว่านั้น = แดง ค่าของ medium กับ aero เป็นการตั้งของทีมให้เข้มกว่า
MARGINS = {COMFORT: 5.0, MEDIUM: 3.0, AERO: 3.0, MTB: 5.0}

OK, NEAR, OUT = "ok", "near", "out"


def status(name, value, mode=COMFORT):
    """OK / NEAR / OUT เทียบกับช่วงของมุมนั้นในโหมดที่เลือก คืน None ถ้าไม่มีค่าหรือไม่มีเกณฑ์"""
    if value is None or name not in RANGES[mode]:
        return None
    low, high = RANGES[mode][name]
    if low <= value <= high:
        return OK
    distance = low - value if value < low else value - high
    return NEAR if distance <= MARGINS[mode] else OUT


def saddle_hint(extension, mode=COMFORT):
    """ทิศทางปรับเบาะจากเข่าเหยียดสุด (เป็นข้อสังเกตเบื้องต้น ยังไม่ใช่ระยะเป็นเซนติเมตร)"""
    result = status("knee", extension, mode)
    if result in (None, OK):
        return None
    return "saddle low?" if extension < RANGES[mode]["knee"][0] else "saddle high?"
