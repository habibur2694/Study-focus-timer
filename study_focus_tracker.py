import csv
import math
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

# ------------------------------------------------------------------ settings
CAM_INDEX = 0
CALIBRATION_S = 5            # seconds of "normal studying" at the start
YAW_LIMIT = 25               # degrees left/right away from your calibrated pose
PITCH_LIMIT = 20             # degrees up/down away from your calibrated pose
LOOK_AWAY_GRACE_S = 2.5      # short glances shorter than this still count as focused
EYES_CLOSED_S = 1.0          # eyes closed longer than this -> drowsy / alert
AWAY_GRACE_S = 3.0           # face missing longer than this -> away
YAWN_JAW = 0.55              # mouth openness (0-1) that counts as a yawn...
YAWN_MIN_S = 1.0             # ...if held this long
PHONE_DETECTION = True       # needs an extra ~4 MB model; set False if it is slow
PHONE_HOLD_S = 1.0           # stay in PHONE state this long after the phone disappears
PHONE_EVERY_N_FRAMES = 3     # run phone detection on every Nth frame (lower = faster alert, more CPU)
SELF_CHECK_MIN = 5           # ask "were you focused?" every N minutes (0 = never)
SELF_CHECK_TIMEOUT_S = 60    # unanswered self-checks are skipped

# ---- real-time alerts
ALERTS_ON = True
VOICE_ON = True              # computer speaks the alert (Windows); otherwise a beep
ALERT_REPEAT_S = 8           # repeat the alert every N seconds while it continues
# state: (text on screen, what the voice says, extra seconds to wait before alerting)
ALERTS = {
    "PHONE":      ("PHONE DETECTEDf", "Phone detected. Please put your phone away.", 0),
    "DROWSY":     ("EYES CLOSED",        "Your eyes are closed. Wake up!",               0),
    "DISTRACTED": ("LOOK BACK AT YOUR BOOK",        "Please look back at your study material.",     1),
    "AWAY":       ("YOU LEFT YOUR DESK",            "You left your desk.",                          3),
}
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "focus_logs")

FACE_MODEL = "face_landmarker.task"
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")
PHONE_MODEL = "efficientdet_lite0.tflite"
PHONE_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
             "efficientdet_lite0/int8/1/efficientdet_lite0.tflite")

STATES = ["FOCUSED", "DISTRACTED", "DROWSY", "PHONE", "AWAY"]
COLORS = {  # BGR
    "FOCUSED": (94, 197, 34), "DISTRACTED": (11, 158, 245), "DROWSY": (246, 92, 139),
    "PHONE": (68, 68, 239), "AWAY": (140, 140, 140), "PAUSED": (180, 180, 180),
    "CALIBRATING": (255, 200, 0),
}


# ------------------------------------------------------------------ focus logic
class FocusLogic:
    """Turns per-frame measurements into a state and keeps time totals.
    Kept separate from the camera so it can be tested without one."""

    def __init__(self):
        self.reset_session()
        self.start_calibration(0.0)

    def reset_session(self):
        self.totals = {s: 0.0 for s in STATES}
        self.events = {"distractions": 0, "drowsy": 0, "yawns": 0, "phone": 0}
        self.state = "FOCUSED"
        self.last_t = None
        self.face_missing_since = None
        self.off_since = None
        self.closed_since = None
        self.yawn_since = None
        self.yawn_counted = False
        self.phone_seen_at = -1e9
        self.timeline = deque(maxlen=600)   # last 600 seconds, one state per second
        self._second_bucket = None

    def start_calibration(self, t):
        self.calibrating = True
        self.calib_start = t
        self.calib = []                      # (yaw, pitch, blink)
        self.base_yaw = self.base_pitch = 0.0
        self.blink_limit = 0.5

    def _finish_calibration(self):
        arr = np.array(self.calib)
        self.base_yaw = float(np.median(arr[:, 0]))
        self.base_pitch = float(np.median(arr[:, 1]))
        base_blink = float(np.median(arr[:, 2]))
        # looking down at a book lowers the eyelids, so "closed" is measured from YOUR baseline
        self.blink_limit = min(0.85, max(0.45, base_blink + 0.35))
        self.calibrating = False

    def update(self, t, face, yaw=0.0, pitch=0.0, blink=0.0, jaw=0.0, phone=False, paused=False):
        """face: bool; yaw/pitch in degrees; blink/jaw in 0..1. Returns the current state label."""
        dt = 0.0 if self.last_t is None else min(0.5, max(0.0, t - self.last_t))
        self.last_t = t

        if paused:
            return "PAUSED"

        if self.calibrating:
            if face:
                self.calib.append((yaw, pitch, blink))
            if t - self.calib_start >= CALIBRATION_S and len(self.calib) >= 15:
                self._finish_calibration()
            return "CALIBRATING"

        if phone:
            self.phone_seen_at = t

        new = self.state
        if not face:
            self.face_missing_since = self.face_missing_since or t
            self.off_since = self.closed_since = self.yawn_since = None
            if t - self.face_missing_since > AWAY_GRACE_S:
                new = "AWAY"
        else:
            self.face_missing_since = None
            off = (abs(yaw - self.base_yaw) > YAW_LIMIT or abs(pitch - self.base_pitch) > PITCH_LIMIT)
            closed = blink > self.blink_limit
            self.off_since = (self.off_since or t) if off else None
            self.closed_since = (self.closed_since or t) if closed else None

            # yawn counting (separate from the state)
            if jaw > YAWN_JAW:
                self.yawn_since = self.yawn_since or t
                if not self.yawn_counted and t - self.yawn_since >= YAWN_MIN_S:
                    self.events["yawns"] += 1
                    self.yawn_counted = True
            else:
                self.yawn_since, self.yawn_counted = None, False

            if t - self.phone_seen_at < PHONE_HOLD_S:
                new = "PHONE"
            elif self.closed_since and t - self.closed_since > EYES_CLOSED_S:
                new = "DROWSY"
            elif self.off_since and t - self.off_since > LOOK_AWAY_GRACE_S:
                new = "DISTRACTED"
            else:
                new = "FOCUSED"

        if new != self.state:
            if new == "DISTRACTED":
                self.events["distractions"] += 1
            elif new == "DROWSY":
                self.events["drowsy"] += 1
            elif new == "PHONE":
                self.events["phone"] += 1
        self.state = new
        self.totals[new] += dt

        sec = int(t)
        if sec != self._second_bucket:
            self._second_bucket = sec
            self.timeline.append(new)
        return new

    @property
    def tracked(self):
        return sum(self.totals.values())

    @property
    def focus_pct(self):
        return 100.0 * self.totals["FOCUSED"] / self.tracked if self.tracked else 0.0


# ------------------------------------------------------------------ helpers
def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def head_angles(matrix):
    """yaw, pitch (degrees) from MediaPipe's 4x4 facial transformation matrix."""
    r = np.array(matrix)[:3, :3]
    angles = cv2.RQDecomp3x3(r)[0]
    return float(angles[1]), float(angles[0])


def beep():
    if sys.platform.startswith("win"):
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass
    else:
        print("\a", end="", flush=True)


_speech_proc = None


def speak(text):
    """Say text out loud without blocking (Windows built-in voice). Falls back to a beep."""
    global _speech_proc
    if not VOICE_ON or not sys.platform.startswith("win"):
        beep()
        return
    import subprocess
    if _speech_proc is not None and _speech_proc.poll() is None:
        return                                  # still speaking the previous alert
    safe = text.replace("'", "")
    cmd = ("Add-Type -AssemblyName System.Speech; "
           "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 1; "
           f"$s.Speak('{safe}')")
    try:
        _speech_proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", cmd],
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        beep()


class AlertManager:
    """Shows a banner + speaks as soon as you pick up your phone, close your eyes, etc."""

    def __init__(self, say=speak):
        self.say = say
        self.state, self.since = None, 0.0
        self.alerted, self.last_alert = False, -1e9
        self.recover_until = 0.0
        self.count = 0

    def update(self, state, t):
        """Returns (banner text, BGR color) to draw, or None."""
        if state != self.state:
            if self.alerted and state == "FOCUSED":
                self.recover_until = t + 1.5      # short "good job" message
            self.state, self.since, self.alerted = state, t, False
        if ALERTS_ON and state in ALERTS:
            text, voice, delay = ALERTS[state]
            if t - self.since >= delay:
                if not self.alerted or t - self.last_alert >= ALERT_REPEAT_S:
                    self.say(voice)
                    self.alerted, self.last_alert = True, t
                    self.count += 1
                return text, COLORS[state]
        if t < self.recover_until:
            return "Good! Back to Studying", COLORS["FOCUSED"]
        return None


def download(path, url):
    if not os.path.exists(path):
        print(f"Downloading {path} …", flush=True)
        urllib.request.urlretrieve(url, path)


def open_camera():
    backends = ([("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF)]
                if sys.platform.startswith("win") else [("default", cv2.CAP_ANY)])
    for name, api in backends:
        for idx in [CAM_INDEX] + [i for i in range(3) if i != CAM_INDEX]:
            print(f"Opening camera {idx} with {name}…", flush=True)
            cap = cv2.VideoCapture(idx, api)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                ok, _ = cap.read()
                if ok:
                    print(f"Camera {idx} ready ({name}).", flush=True)
                    return cap
            cap.release()
    raise SystemExit("Could not open any camera. Close other apps using it and check "
                     "Windows Settings > Privacy > Camera.")


class CameraStream:
    def __init__(self, cap):
        self.cap, self.frame, self.new = cap, None, False
        self.lock, self.running = threading.Lock(), True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame, self.new = f, True

    def latest(self):
        with self.lock:
            f, new, self.new = self.frame, self.new, False
        return f, new

    def stop(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


# ------------------------------------------------------------------ logging & accuracy
class Recorder:
    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.start = datetime.now()
        self.log_path = os.path.join(LOG_DIR, f"session_{self.start:%Y%m%d_%H%M%S}.csv")
        self.log_f = open(self.log_path, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_f)
        self.log.writerow(["time", "state", "face", "yaw_dev", "pitch_dev", "eyes_closed", "mouth_open", "phone"])
        self.last_sec = None

    def per_second(self, state, face, yaw_dev, pitch_dev, blink, jaw, phone):
        now = datetime.now()
        sec = now.replace(microsecond=0)
        if sec != self.last_sec:
            self.last_sec = sec
            self.log.writerow([sec.isoformat(sep=" "), state, int(face), round(yaw_dev, 1),
                               round(pitch_dev, 1), round(blink, 2), round(jaw, 2), int(phone)])

    def self_check(self, answer_focused, tracker_frac, window_s):
        path = os.path.join(LOG_DIR, "self_checks.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "you_said_focused", "tracker_focused_fraction", "tracker_says_focused", "window_s"])
            w.writerow([datetime.now().isoformat(sep=" ", timespec="seconds"), int(answer_focused),
                        round(tracker_frac, 3), int(tracker_frac >= 0.5), round(window_s)])

    def close(self, logic):
        self.log_f.close()
        path = os.path.join(LOG_DIR, "sessions.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["start", "end", "tracked_min", "focused_min", "focus_pct", "distracted_min",
                            "drowsy_min", "phone_min", "away_min", "distractions", "drowsy_events",
                            "yawns", "phone_events"])
            t = logic.totals
            w.writerow([self.start.isoformat(sep=" ", timespec="seconds"),
                        datetime.now().isoformat(sep=" ", timespec="seconds"),
                        round(logic.tracked / 60, 1), round(t["FOCUSED"] / 60, 1), round(logic.focus_pct, 1),
                        round(t["DISTRACTED"] / 60, 1), round(t["DROWSY"] / 60, 1), round(t["PHONE"] / 60, 1),
                        round(t["AWAY"] / 60, 1), logic.events["distractions"], logic.events["drowsy"],
                        logic.events["yawns"], logic.events["phone"]])


def accuracy_report(path=None):
    """Compare your Y/N self-checks with the tracker. 'Positive' = focused."""
    path = path or os.path.join(LOG_DIR, "self_checks.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    y = np.array([int(r["you_said_focused"]) for r in rows])
    p = np.array([int(r["tracker_says_focused"]) for r in rows])
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    n = len(rows)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp and (prec + rec) else float("nan")
    return dict(n=n, accuracy=(tp + tn) / n, precision=prec, recall=rec, f1=f1,
                tp=tp, tn=tn, fp=fp, fn=fn)


# ------------------------------------------------------------------ drawing
PANEL_W = 320


def draw(frame, logic, label, info, prompt, banner=None, phone_box=None, eyes_closed_s=0.0):
    h, w = frame.shape[:2]
    panel = np.full((h, PANEL_W, 3), (32, 27, 24), np.uint8)
    col = COLORS.get(label, (200, 200, 200))
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 6)

    def text(img, s, y, scale=0.6, color=(235, 235, 235), thick=1, x=18):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    cv2.rectangle(panel, (12, 14), (PANEL_W - 12, 64), col, -1)
    text(panel, label, 49, 0.95, (20, 20, 20), 2, x=24)

    text(panel, "Focused time", 98, 0.55, (170, 170, 170))
    text(panel, fmt(logic.totals["FOCUSED"]), 140, 1.3, (255, 255, 255), 2)
    text(panel, f"Tracked {fmt(logic.tracked)}   Focus {logic.focus_pct:4.0f}%", 172, 0.5)

    y = 206
    for s in ["DISTRACTED", "DROWSY", "PHONE", "AWAY"]:
        cv2.rectangle(panel, (18, y - 11), (30, y + 1), COLORS[s], -1)
        text(panel, f"{s.title():<11}{fmt(logic.totals[s])}", y, 0.5, x=40)
        y += 24
    e = logic.events
    text(panel, f"Distractions {e['distractions']}  Yawns {e['yawns']}", y + 6, 0.5)
    text(panel, f"Drowsy {e['drowsy']}  Phone {e['phone']}", y + 30, 0.5)

    # timeline of the last 10 minutes
    ty = h - 70
    text(panel, "Last 10 min", ty - 8, 0.45, (170, 170, 170))
    tl = list(logic.timeline)
    bw = (PANEL_W - 36) / 600
    cv2.rectangle(panel, (18, ty), (PANEL_W - 18, ty + 18), (60, 60, 60), -1)
    for i, s in enumerate(tl):
        x0 = int(18 + (600 - len(tl) + i) * bw)
        cv2.rectangle(panel, (x0, ty), (int(x0 + bw) + 1, ty + 18), COLORS[s], -1)
    text(panel, "P pause  C recalibrate  Q quit", h - 18, 0.45, (150, 150, 150))

    # small live readings on the camera image
    if info:
        text(frame, info, h - 14, 0.5, (255, 255, 255), 1, x=12)
    if label == "CALIBRATING":
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        text(frame, "Calibrating: look at your book/screen as you normally study", 38, 0.6,
             COLORS["CALIBRATING"], 2, x=12)
    if phone_box is not None:
        x, y, bw_, bh_ = phone_box
        cv2.rectangle(frame, (x, y), (x + bw_, y + bh_), COLORS["PHONE"], 3)
        text(frame, "phone", y - 8 if y > 20 else y + 20, 0.6, COLORS["PHONE"], 2, x=x)
    if eyes_closed_s > 0.3:
        text(frame, f"Eyes closed {eyes_closed_s:.1f}s", 90, 0.8, COLORS["DROWSY"], 2, x=12)
    if banner:
        msg, bcol = banner
        # flashing banner at the top of the camera image
        if int(time.time() * 3) % 2 == 0 or bcol == COLORS["FOCUSED"]:
            cv2.rectangle(frame, (0, 0), (w, 70), bcol, -1)
            (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
            text(frame, msg, 47, 1.0, (255, 255, 255), 3, x=max(10, (w - tw) // 2))
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), bcol, 14)
    if prompt:
        cv2.rectangle(frame, (0, h // 2 - 50), (w, h // 2 + 50), (0, 0, 0), -1)
        text(frame, prompt, h // 2 - 8, 0.75, (0, 230, 255), 2, x=20)
        text(frame, "Press  Y = yes, focused    N = no", h // 2 + 28, 0.65, (255, 255, 255), 1, x=20)
    return np.hstack([frame, panel])


# ------------------------------------------------------------------ main
def main():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    download(FACE_MODEL, FACE_URL)
    face_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    phone_det = None
    if PHONE_DETECTION:
        try:
            download(PHONE_MODEL, PHONE_URL)
            phone_det = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=PHONE_MODEL),
                running_mode=vision.RunningMode.IMAGE, score_threshold=0.40,
                category_allowlist=["cell phone"], max_results=1))
        except Exception as err:
            print("Phone detection disabled:", err)

    stream = CameraStream(open_camera())
    logic, rec = FocusLogic(), Recorder()
    win = "Study Focus Tracker"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    paused, frame_no, last_ts, phone_now = False, 0, 0, False
    alerts = AlertManager()
    phone_hits, phone_box = 0, None
    pending_key = 255
    t0 = time.time()
    logic.start_calibration(0.0)
    check_due = SELF_CHECK_MIN * 60 if SELF_CHECK_MIN else None
    window_focus_start, window_tracked_start = 0.0, 0.0
    prompt_since = None

    print("Running. Look at your study material for 5 s to calibrate. Press Q in the window to finish.")
    while True:
        frame, is_new = stream.latest()
        k = cv2.waitKey(1) & 0xFF
        if k != 255:
            pending_key = k                  # don't lose key presses between camera frames
        if frame is None or not is_new:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        key, pending_key = pending_key, 255
        if key in (ord("Y"), ord("N"), ord("P"), ord("C"), ord("Q")):
            key += 32                        # accept capital letters too
        frame = cv2.flip(frame, 1)
        t = time.time() - t0
        frame_no += 1

        ts = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = ts
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = face_lm.detect_for_video(mp_img, ts)

        face = bool(res.face_landmarks)
        yaw = pitch = blink = jaw = 0.0
        if face:
            if res.facial_transformation_matrixes:
                yaw, pitch = head_angles(res.facial_transformation_matrixes[0])
            bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
            blink = (bs.get("eyeBlinkLeft", 0) + bs.get("eyeBlinkRight", 0)) / 2
            jaw = bs.get("jawOpen", 0)
            # draw a few landmarks (eyes, mouth) lightly
            hgt, wid = frame.shape[:2]
            for i in (33, 133, 362, 263, 13, 14, 61, 291, 1):
                p = res.face_landmarks[0][i]
                cv2.circle(frame, (int(p.x * wid), int(p.y * hgt)), 2, (255, 255, 255), -1)

        if phone_det is not None and frame_no % PHONE_EVERY_N_FRAMES == 0:
            dets = phone_det.detect(mp_img).detections
            if dets:
                bb = dets[0].bounding_box
                phone_box = (bb.origin_x, bb.origin_y, bb.width, bb.height)
                phone_hits = min(3, phone_hits + 1)
            else:
                phone_hits = max(0, phone_hits - 1)
                if phone_hits == 0:
                    phone_box = None
            phone_now = phone_hits >= 2        # 2 detections in a row = real phone, not a glitch

        label = logic.update(t, face, yaw, pitch, blink, jaw, phone_now, paused)
        yaw_dev, pitch_dev = yaw - logic.base_yaw, pitch - logic.base_pitch
        if label not in ("CALIBRATING", "PAUSED"):
            rec.per_second(label, face, yaw_dev, pitch_dev, blink, jaw, phone_now)

        # ---- self-check ("ground truth" for accuracy)
        prompt = None
        if check_due is not None and not paused and not logic.calibrating:
            if prompt_since is None and logic.tracked >= check_due:
                prompt_since = t
                beep()
            if prompt_since is not None:
                prompt = f"Were you focused in the last {SELF_CHECK_MIN} min?"
                answer = {ord("y"): True, ord("n"): False}.get(key)
                timed_out = t - prompt_since > SELF_CHECK_TIMEOUT_S
                if answer is not None or timed_out:
                    win_tracked = logic.tracked - window_tracked_start
                    win_focus = logic.totals["FOCUSED"] - window_focus_start
                    if answer is not None and win_tracked > 0:
                        rec.self_check(answer, win_focus / win_tracked, win_tracked)
                    window_tracked_start, window_focus_start = logic.tracked, logic.totals["FOCUSED"]
                    check_due = logic.tracked + SELF_CHECK_MIN * 60
                    prompt_since = None

        info = (f"yaw {yaw_dev:+.0f}  pitch {pitch_dev:+.0f}  eyes {blink:.2f}  mouth {jaw:.2f}"
                + ("  PHONE" if phone_now else "")) if face else "no face"
        banner = None if label in ("CALIBRATING", "PAUSED") else alerts.update(label, t)
        eyes_s = (t - logic.closed_since) if (face and logic.closed_since and not logic.calibrating) else 0.0
        cv2.imshow(win, draw(frame, logic, label, info, prompt, banner,
                             phone_box if phone_now else None, eyes_s))

        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("c"):
            logic.start_calibration(t)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    stream.stop()
    cv2.destroyAllWindows()
    rec.close(logic)

    # ---- final report
    e = logic.events
    print("\n========== Session report ==========")
    print(f"Tracked time : {fmt(logic.tracked)}")
    print(f"Focused      : {fmt(logic.totals['FOCUSED'])}  ({logic.focus_pct:.0f}%)")
    for s in ["DISTRACTED", "DROWSY", "PHONE", "AWAY"]:
        print(f"{s.title():<13}: {fmt(logic.totals[s])}")
    print(f"Events       : {e['distractions']} distractions, {e['drowsy']} drowsy, "
          f"{e['yawns']} yawns, {e['phone']} phone")
    acc = accuracy_report()
    if acc:
        print(f"\nAccuracy vs. your self-checks (all sessions, n={acc['n']}):")
        print(f"  accuracy {acc['accuracy']:.2f}   precision {acc['precision']:.2f}   "
              f"recall {acc['recall']:.2f}   F1 {acc['f1']:.2f}")
        print(f"  (TP {acc['tp']}, TN {acc['tn']}, FP {acc['fp']}, FN {acc['fn']}) — "
              "needs ~30+ answers, with some 'N', to mean much.")
    print(f"\nLogs saved in: {LOG_DIR}")


if __name__ == "__main__":
    main()