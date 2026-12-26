"""ช่วงมุมตามหลักการยศาสตร์ของจักรยานเสือหมอบ (มุมภายใน 180 = เหยียดตรง)

ที่มาและข้อจำกัดอยู่ใน docs/ergonomics-road-reference.md ตัวเลขเป็นจุดเริ่มต้นสำหรับปรับท่านั่ง
ไม่ใช่เกณฑ์ผ่าน/ไม่ผ่าน และต้องให้ผู้เชี่ยวชาญตรวจก่อนใช้จริง
"""

# ช่วงที่ยอมรับ (ต่ำสุด, สูงสุด) ของมุมภายใน
RANGES = {
    "knee": (140.0, 155.0),   # เข่าเหยียดสุดที่จุดล่างสุดของรอบ = งอ 25-40 องศา
    "elbow": (150.0, 165.0),  # มือจับที่ฮู้ด แขนงอ 15-30 องศา (Burt 2014; Swift & Vogel 2015)
}
MARGIN = 5.0  # นอกช่วงไม่เกินค่านี้ = เตือน (เหลือง) ไกลกว่านั้น = แดง

OK, NEAR, OUT = "ok", "near", "out"


def status(name, value):
    """OK / NEAR / OUT เทียบกับช่วงของมุมนั้น คืน None ถ้าไม่มีค่าหรือไม่มีเกณฑ์"""
    if value is None or name not in RANGES:
        return None
    low, high = RANGES[name]
    if low <= value <= high:
        return OK
    distance = low - value if value < low else value - high
    return NEAR if distance <= MARGIN else OUT


def saddle_hint(extension):
    """ทิศทางปรับเบาะจากเข่าเหยียดสุด (เป็นข้อสังเกตเบื้องต้น ยังไม่ใช่ระยะเป็นเซนติเมตร)"""
    result = status("knee", extension)
    if result in (None, OK):
        return None
    return "saddle low?" if extension < RANGES["knee"][0] else "saddle high?"
