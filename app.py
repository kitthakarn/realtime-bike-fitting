"""หน้าเว็บ Pedal Fit: วัดมุมสด บันทึกสรุปเซสชันลง SQLite

    .\\.venv-yolo\\Scripts\\python app.py
    แล้วเปิด http://127.0.0.1:8000  (ใช้ได้เฉพาะในเครื่องนี้)
"""
import argparse
import json
import secrets
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from bikefit import ergonomics
from bikefit.angles import JOINTS, MIN_CONFIDENCE
from bikefit.detectors import DEFAULT_MODEL, create_detector
from bikefit.engine import Measurer
from bikefit.overlay import GREEN, angle_arcs, arc_colors, fit_to_screen, skeleton
from bikefit.store import Store

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
CLIP_FOLDERS = ("own", "samples")


def list_sources():
    sources = {f"cam{i}": {"label": f"เว็บแคม {i}", "capture": i} for i in (0, 1)}
    for folder in CLIP_FOLDERS:
        for path in sorted((ROOT / "data" / "clips" / folder).glob("*.mp4")):
            sources[f"{folder}/{path.name}"] = {"label": f"คลิป {folder}/{path.stem}", "capture": str(path)}
    return sources


class Runner:
    """เธรดเดียวที่อ่านภาพ วัดมุม และเก็บภาพล่าสุดให้หน้าเว็บ"""

    def __init__(self, model):
        self.model = model
        self.control = threading.Lock()  # กันการกดเริ่ม/หยุด/บันทึกซ้อนกัน
        self.changed = threading.Condition()
        self.thread = None
        self.stopping = threading.Event()
        self.jpeg, self.sequence = None, 0
        self._reset("idle")

    def _reset(self, status, message=""):
        self.state = {"status": status, "message": message, "saved": False}
        self.measurer, self.owner, self.elapsed, self.source = None, None, 0.0, ""

    def start(self, source_id, side, mode, markers, owner):
        sources = list_sources()
        if source_id not in sources or side not in ("left", "right") or mode not in ergonomics.RANGES \
                or markers not in (None, "blue", "green", "pink"):
            raise ValueError("ตัวเลือกไม่ถูกต้อง")
        with self.control:
            self._halt()
            self._reset("starting")
            self.jpeg = None
            self.owner, self.source = owner, source_id
            self.stopping.clear()
            self.thread = threading.Thread(target=self._run, daemon=True,
                                           args=(sources[source_id]["capture"], side, mode, markers))
            self.thread.start()

    def stop(self):
        with self.control:
            self._halt()

    def _halt(self):
        if self.thread:
            self.stopping.set()
            self.thread.join()
            self.thread = None

    def save(self, user_id, store):
        with self.control:
            self._halt()
            if not self.measurer or not self.measurer.frames:
                raise ValueError("ยังไม่มีข้อมูลให้บันทึก")
            if self.state["saved"]:
                raise ValueError("เซสชันนี้บันทึกแล้ว")
            if self.owner not in (None, user_id):
                raise ValueError("เซสชันนี้เป็นของผู้ใช้อื่น")
            store.save(user_id, self.measurer.summary(self.elapsed, self.source))
            self.state["saved"] = True

    def _run(self, capture_arg, side, mode, markers):
        capture = None
        try:
            with create_detector(self.model, video=True) as detector:
                capture = cv2.VideoCapture(capture_arg)
                if not capture.isOpened():
                    raise RuntimeError("เปิดกล้องหรือคลิปไม่ได้")
                is_camera = isinstance(capture_arg, int)
                fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
                self.measurer = Measurer(detector, self.model, side, mode, markers)
                start = time.perf_counter()
                index, last_ms = 0, -1
                while not self.stopping.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        break
                    now_ms = int((time.perf_counter() - start) * 1000) if is_camera else int(index * 1000 / fps)
                    now_ms = last_ms = max(now_ms, last_ms + 1)
                    index += 1
                    result = self.measurer.process(frame, now_ms)
                    # กล้องนับเวลาจริง คลิปนับตามเวลาในคลิป
                    self.elapsed = time.perf_counter() - start if is_camera else index / fps
                    self._publish(result, mode)
                    if not is_camera:
                        self.stopping.wait(max(0.0, start + index / fps - time.perf_counter()))
            self.state = {**self.state, "status": "ended"}
        except FileNotFoundError:
            self.state = dict(self.state, status="error", message=f"ไม่พบไฟล์โมเดล {Path(self.model).name} ในโฟลเดอร์ models/")
        except Exception as error:  # แสดงบนหน้าเว็บแทนที่เธรดจะตายเงียบ
            self.state = dict(self.state, status="error", message=str(error))
        finally:
            if capture is not None:
                capture.release()
            with self.changed:
                self.changed.notify_all()

    def _publish(self, result, mode):
        view, scaled = fit_to_screen(result["image"], result["drawn"])
        good = {j: p for j, p in scaled.items() if result["scores"][j] >= MIN_CONFIDENCE}
        skeleton(view, good, GREEN)
        shown, tracker = result["shown"], self.measurer.tracker
        angle_arcs(view, good, shown, arc_colors(shown, tracker, mode))
        ok, data = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])
        summary = self.measurer.summary(self.elapsed)
        extension = tracker.cycles[-1].extension if tracker.cycles else None
        values = {"knee": extension, "elbow": shown["elbow"], "shoulder": shown["shoulder"], "torso": shown["torso"]}
        self.state = dict(
            self.state,
            status="running",
            values=values,
            judged={name: ergonomics.status(name, value, mode) for name, value in values.items()},
            knee_now=shown["knee"],
            hint=ergonomics.saddle_hint(extension, mode),
            cycles=len(tracker.cycles),
            elapsed=self.elapsed,
            confidence=result["lowest"],
            valid=summary["valid"],
            missing=[j for j in JOINTS if j not in good],
            offset=result["offset"],
        )
        if ok:
            with self.changed:
                self.jpeg, self.sequence = data.tobytes(), self.sequence + 1
                self.changed.notify_all()


class Handler(BaseHTTPRequestHandler):
    runner = store = None
    tokens = {}  # คุกกี้ -> (id, ชื่อ) หายเมื่อปิดโปรแกรม

    def log_message(self, *args):
        pass

    def _local(self):
        # กันเว็บอื่นหลอกเบราว์เซอร์ให้เรียกเข้ามาผ่านชื่อโดเมนที่ชี้มาเครื่องนี้
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def _user(self):
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        return self.tokens.get(cookie["pf"].value) if "pf" in cookie else None

    def _send(self, status, body, kind="application/json; charset=utf-8", headers=()):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._local():
            return self._send(403, {"error": "forbidden"})
        path = self.path.split("?")[0]
        user = self._user()
        if path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/options":
            self._send(200, {
                "sources": [{"id": k, "label": v["label"]} for k, v in list_sources().items()],
                "ranges": ergonomics.RANGES,
                "model": Path(self.runner.model).stem,
                "user": user[1] if user else None,
            })
        elif path == "/api/state":
            self._send(200, self.runner.state)
        elif path == "/api/sessions":
            self._send(200, self.store.sessions(user[0])) if user else self._send(401, {"error": "ยังไม่ได้เข้าสู่ระบบ"})
        elif path == "/video":
            self._stream()
        else:
            self._send(404, {"error": "not found"})

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seen = -1
        try:
            while True:
                with self.runner.changed:
                    self.runner.changed.wait_for(lambda: self.runner.sequence != seen, timeout=5)
                    jpeg, seen = self.runner.jpeg, self.runner.sequence
                if jpeg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                                     + jpeg + b"\r\n")
        except (ConnectionError, TimeoutError):
            pass  # ปิดหน้าเว็บแล้ว

    def do_POST(self):
        # บังคับ JSON: ฟอร์มจากเว็บอื่นส่งชนิดนี้ไม่ได้
        if not self._local() or not self.headers.get("Content-Type", "").startswith("application/json"):
            return self._send(403, {"error": "forbidden"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 10_000:
                raise ValueError("ข้อมูลยาวเกินไป")
            body = json.loads(self.rfile.read(length) or b"{}")
            self._post(self.path, body, self._user())
        except ValueError as error:
            self._send(400, {"error": str(error)})

    def _post(self, path, body, user):
        if path in ("/api/register", "/api/login"):
            name, password = body.get("username"), body.get("password")
            if path == "/api/register":
                user_id = self.store.register(name, password)
            else:
                user_id = self.store.login(name, password)
                if user_id is None:
                    return self._send(401, {"error": "ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง"})
            token = secrets.token_urlsafe(32)
            self.tokens[token] = (user_id, name.strip())
            return self._send(200, {"user": name.strip()},
                              headers=[("Set-Cookie", f"pf={token}; HttpOnly; SameSite=Strict; Path=/")])
        if path == "/api/logout":
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            if "pf" in cookie:
                self.tokens.pop(cookie["pf"].value, None)
            return self._send(200, {})
        if path == "/api/start":
            self.runner.start(body.get("source"), body.get("side"), body.get("mode"), body.get("markers") or None,
                              user[0] if user else None)
        elif path == "/api/stop":
            self.runner.stop()
        elif path == "/api/save":
            if not user:
                return self._send(401, {"error": "เข้าสู่ระบบก่อนจึงบันทึกได้"})
            self.runner.save(user[0], self.store)
        else:
            return self._send(404, {"error": "not found"})
        self._send(200, self.runner.state)


def default_model():
    yolo = ROOT / "models" / "yolo26n-pose.pt"
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return DEFAULT_MODEL
    return yolo if yolo.is_file() else DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description="Pedal Fit web app")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", help="ค่าเริ่มต้น YOLO26n ถ้าใช้ได้ ไม่เช่นนั้น MediaPipe")
    parser.add_argument("--db", default=ROOT / "data" / "sessions" / "pedalfit.db")
    args = parser.parse_args()
    Handler.runner = Runner(args.model or default_model())
    Handler.store = Store(args.db)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"เปิด http://127.0.0.1:{args.port}  (กด Ctrl+C เพื่อปิด)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        Handler.runner.stop()


if __name__ == "__main__":
    main()
