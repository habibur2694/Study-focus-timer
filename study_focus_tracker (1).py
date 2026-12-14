import csv
import math
import os
import re
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import date, datetime, timedelta

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

# ================================================================== settings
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
PHONE_EVERY_N_FRAMES = 3     # run phone detection on every Nth frame
SELF_CHECK_MIN = 5           # ask "were you focused?" every N minutes (0 = never)
SELF_CHECK_TIMEOUT_S = 60    # unanswered self-checks are skipped

# ---- real-time alerts
ALERTS_ON = True
VOICE_ON = True              # computer speaks the alert (Windows); otherwise a beep
ALERT_REPEAT_S = 8           # repeat the alert every N seconds while it continues
ALERTS = {  # state: (text on screen, voice, extra seconds before alerting)
    "PHONE":      ("PHONE DETECTED!", "Phone detected. Please put your phone away.", 0),
    "DROWSY":     ("EYES CLOSED!",        "Your eyes are closed. Wake up!",               0),
    "DISTRACTED": ("LOOK BACK AT YOUR BOOK",        "Please look back at your study material.",     1),
    "AWAY":       ("YOU LEFT YOUR DESK",            "You left your desk.",                          3),
}

# ---- study helpers
DAILY_GOAL_MIN = 180         # focused minutes per day
POMODORO_ON = True
POMODORO_FOCUS_MIN = 25      # focused minutes before a break
SHORT_BREAK_MIN = 5
LONG_BREAK_MIN = 15
LONG_BREAK_EVERY = 4         # every 4th break is long
EYE_REST_MIN = 20            # 20-20-20 rule (0 = off)
EYE_REST_S = 20
PERCLOS_WINDOW_S = 60        # tiredness window
PERCLOS_ALERT = 0.15         # eyes closed >15% of the last minute -> "you look tired"
TIRED_REPEAT_S = 120
POSTURE_ON = True
SLOUCH_DROP = 0.10           # face dropped by 10% of the image height vs. calibration
LEAN_IN_SCALE = 1.25         # face 25% bigger than calibration = too close to the screen
POSTURE_HOLD_S = 5
POSTURE_REPEAT_S = 60
OTHER_PERSON_HOLD_S = 3
OTHER_PERSON_REPEAT_S = 60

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
    "CALIBRATING": (255, 200, 0), "BREAK": (235, 160, 60), "EYE REST": (230, 210, 90),
    "GOAL": (0, 200, 255), "WELLBEING": (180, 120, 255),
}

SESSION_HEADER = ["start", "end", "subject", "tracked_min", "focused_min", "focus_pct",
                  "distracted_min", "drowsy_min", "phone_min", "away_min", "distractions",
                  "drowsy_events", "yawns", "phone_events", "pomodoros", "avg_perclos",
                  "tired_alerts", "posture_alerts", "other_person_events"]
LOG_HEADER = ["time", "subject", "state", "face", "n_faces", "yaw_dev", "pitch_dev", "eyes_closed",
              "mouth_open", "phone", "perclos", "blink_rate", "face_y_dev", "face_scale_rel"]


# ================================================================== focus logic
class FocusLogic:
    """Turns per-frame measurements into a state and keeps time totals (testable without a camera)."""

    def __init__(self):
        self.reset_session()
        self.start_calibration(0.0)

    def reset_session(self):
        self.totals = {s: 0.0 for s in STATES}
        self.events = {"distractions": 0, "drowsy": 0, "yawns": 0, "phone": 0}
        self.state = "FOCUSED"
        self.last_t = None
        self.face_missing_since = self.off_since = self.closed_since = self.yawn_since = None
        self.yawn_counted = False
        self.phone_seen_at = -1e9
        self.timeline = deque(maxlen=600)   # last 600 seconds, one state per second
        self._second_bucket = None

    def start_calibration(self, t):
        self.calibrating = True
        self.calib_start = t
        self.calib = []                      # (yaw, pitch, blink, face_y, face_scale)
        self.base_yaw = self.base_pitch = 0.0
        self.blink_limit = 0.5
        self.base_face_y = self.base_scale = None

    def _finish_calibration(self):
        arr = np.array(self.calib, dtype=float)
        self.base_yaw = float(np.median(arr[:, 0]))
        self.base_pitch = float(np.median(arr[:, 1]))
        # looking down at a book lowers the eyelids, so "closed" is measured from YOUR baseline
        self.blink_limit = min(0.85, max(0.45, float(np.median(arr[:, 2])) + 0.35))
        if not np.isnan(arr[:, 3]).all():
            self.base_face_y = float(np.nanmedian(arr[:, 3]))
            self.base_scale = float(np.nanmedian(arr[:, 4]))
        self.calibrating = False

    def update(self, t, face, yaw=0.0, pitch=0.0, blink=0.0, jaw=0.0, phone=False, paused=False,
               face_y=None, face_scale=None):
        """face: bool; yaw/pitch in degrees; blink/jaw 0..1; face_y/face_scale normalised. Returns state."""
        dt = 0.0 if self.last_t is None else min(0.5, max(0.0, t - self.last_t))
        self.last_t = t
        if paused:
            self.off_since = self.closed_since = self.face_missing_since = None
            return "PAUSED"

        if self.calibrating:
            if face:
                self.calib.append((yaw, pitch, blink,
                                   np.nan if face_y is None else face_y,
                                   np.nan if face_scale is None else face_scale))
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
            off = abs(yaw - self.base_yaw) > YAW_LIMIT or abs(pitch - self.base_pitch) > PITCH_LIMIT
            closed = blink > self.blink_limit
            self.off_since = (self.off_since or t) if off else None
            self.closed_since = (self.closed_since or t) if closed else None

            if jaw > YAWN_JAW:                                    # yawn counting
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
            key = {"DISTRACTED": "distractions", "DROWSY": "drowsy", "PHONE": "phone"}.get(new)
            if key:
                self.events[key] += 1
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


class Wellbeing:
    """Tiredness (PERCLOS + blink rate), posture and other-person detection."""

    def __init__(self):
        self.samples = deque()          # (t, closed)
        self.closed_sum = 0
        self.closed_start = None
        self.blinks = deque()
        self.slouch_since = self.multi_since = None
        self.last = {"tired": -1e9, "posture": -1e9, "person": -1e9}
        self.events = {"tired": 0, "posture": 0, "other_person": 0}
        self.perclos = 0.0
        self.perclos_sum = 0.0
        self.perclos_n = 0
        self.slouching = False

    @property
    def window_span(self):
        return self.samples[-1][0] - self.samples[0][0] if len(self.samples) > 1 else 0.0

    @property
    def blink_rate(self):
        span = min(60.0, max(1.0, self.window_span))
        return len(self.blinks) * 60.0 / span

    @property
    def avg_perclos(self):
        return self.perclos_sum / self.perclos_n if self.perclos_n else 0.0

    def update(self, t, logic, face, blink, face_y, face_scale, n_faces, active):
        """active = currently counting study time. Returns a list of (kind, text, voice)."""
        out = []
        if not active:
            self.closed_start = self.slouch_since = self.multi_since = None
            self.slouching = False
            return out

        # --- PERCLOS + blinks
        closed = bool(face and blink > logic.blink_limit)
        self.samples.append((t, closed))
        self.closed_sum += closed
        while self.samples and t - self.samples[0][0] > PERCLOS_WINDOW_S:
            self.closed_sum -= self.samples.popleft()[1]
        self.perclos = self.closed_sum / len(self.samples)
        self.perclos_sum += self.perclos
        self.perclos_n += 1
        if closed and self.closed_start is None:
            self.closed_start = t
        elif not closed and self.closed_start is not None:
            if 0.04 <= t - self.closed_start <= 0.5:      # longer closures are not blinks
                self.blinks.append(t)
            self.closed_start = None
        while self.blinks and t - self.blinks[0] > 60:
            self.blinks.popleft()
        if (self.window_span >= 30 and self.perclos > PERCLOS_ALERT
                and t - self.last["tired"] >= TIRED_REPEAT_S):
            self.last["tired"] = t
            self.events["tired"] += 1
            out.append(("tired", "YOU LOOK TIRED! Take a short break",
                        "You look tired. Maybe take a short break."))

        # --- posture
        if POSTURE_ON and face and logic.base_face_y is not None and face_y is not None:
            slouch = ((face_y - logic.base_face_y) > SLOUCH_DROP
                      or (logic.base_scale and face_scale / logic.base_scale > LEAN_IN_SCALE))
            self.slouch_since = (self.slouch_since or t) if slouch else None
            self.slouching = bool(slouch)
            if (self.slouch_since and t - self.slouch_since >= POSTURE_HOLD_S
                    and t - self.last["posture"] >= POSTURE_REPEAT_S):
                self.last["posture"] = t
                self.events["posture"] += 1
                out.append(("posture", "SIT UP STRAIGHT", "Please sit up straight."))
        else:
            self.slouch_since, self.slouching = None, False

        # --- someone else in view
        self.multi_since = (self.multi_since or t) if n_faces >= 2 else None
        if (self.multi_since and t - self.multi_since >= OTHER_PERSON_HOLD_S
                and t - self.last["person"] >= OTHER_PERSON_REPEAT_S):
            self.last["person"] = t
            self.events["other_person"] += 1
            out.append(("person", "SOMEONE ELSE IS HERE", "Someone else is with you."))
        return out


class StudyPlanner:
    """Pomodoro breaks and 20-20-20 eye rests."""

    def __init__(self, say):
        self.say = say
        self.mode = "STUDY"
        self.focus_mark = 0.0          # FOCUSED total at the last break
        self.eye_mark = 0.0            # tracked total at the last eye rest
        self.pomodoros = 0
        self.break_end = None
        self.break_len = 0
        self.eye_rest_until = -1.0

    def eye_rest_active(self, t):
        return self.mode == "STUDY" and t < self.eye_rest_until

    def start_break(self, t, manual=False):
        if not manual:
            self.pomodoros += 1
        long_break = (not manual) and self.pomodoros % LONG_BREAK_EVERY == 0
        self.break_len = (LONG_BREAK_MIN if long_break else SHORT_BREAK_MIN) * 60
        self.mode, self.break_end = "BREAK", t + self.break_len
        self.eye_rest_until = -1.0
        if manual:
            self.say("Break started.", True)
        else:
            self.say(f"Great work! Pomodoro {self.pomodoros} done. "
                     f"Take a {self.break_len // 60} minute break.", True)

    def end_break(self, t, logic):
        self.mode, self.break_end = "STUDY", None
        self.focus_mark = logic.totals["FOCUSED"]
        self.eye_mark = logic.tracked
        self.say("Break is over. Back to study.", True)

    def toggle_break(self, t, logic):
        if self.mode == "BREAK":
            self.end_break(t, logic)
        else:
            self.start_break(t, manual=True)

    def update(self, t, logic, counting):
        if self.mode == "BREAK":
            if t >= self.break_end:
                self.end_break(t, logic)
            return
        if POMODORO_ON and logic.totals["FOCUSED"] - self.focus_mark >= POMODORO_FOCUS_MIN * 60:
            self.start_break(t)
        elif (EYE_REST_MIN and counting and t >= self.eye_rest_until
              and logic.tracked - self.eye_mark >= EYE_REST_MIN * 60):
            self.eye_rest_until = t + EYE_REST_S
            self.eye_mark = logic.tracked
            self.say("Eye rest. Look at something far away for 20 seconds.", True)

    def status(self, t, logic):
        if self.mode == "BREAK":
            return f"BREAK  {fmt(max(0, self.break_end - t))[2:]} left"
        if not POMODORO_ON:
            return ""
        left = POMODORO_FOCUS_MIN * 60 - (logic.totals["FOCUSED"] - self.focus_mark)
        return f"{self.pomodoros + 1} Break in {fmt(max(0, left))[2:]}"


class DailyGoal:
    """Today's focused minutes (from earlier sessions + this one) and the streak of days at goal."""

    def __init__(self, sessions_path, goal_min=DAILY_GOAL_MIN, today=None):
        self.goal_s = goal_min * 60
        self.today = today or date.today()
        per_day = {}
        if os.path.exists(sessions_path):
            with open(sessions_path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        d = datetime.fromisoformat(r["start"]).date()
                        per_day[d] = per_day.get(d, 0.0) + float(r["focused_min"] or 0) * 60
                    except (ValueError, KeyError, TypeError):
                        pass
        self.before_today = per_day.get(self.today, 0.0)
        streak, d = 0, self.today - timedelta(days=1)
        while per_day.get(d, 0.0) >= self.goal_s:
            streak, d = streak + 1, d - timedelta(days=1)
        self.past_streak = streak
        self.celebrated = self.before_today >= self.goal_s

    def today_s(self, logic):
        return self.before_today + logic.totals["FOCUSED"]

    def streak(self, logic):
        return self.past_streak + (1 if self.today_s(logic) >= self.goal_s else 0)

    def just_reached(self, logic):
        if not self.celebrated and self.today_s(logic) >= self.goal_s:
            self.celebrated = True
            return True
        return False


# ================================================================== helpers
def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def head_angles(matrix):
    """yaw, pitch (degrees) from MediaPipe's 4x4 facial transformation matrix."""
    angles = cv2.RQDecomp3x3(np.array(matrix)[:3, :3])[0]
    return float(angles[1]), float(angles[0])


def main_face_index(face_landmarks):
    """The biggest face (widest eye distance) is the student; others are 'other people'."""
    best, best_scale = None, -1.0
    for i, lms in enumerate(face_landmarks):
        scale = abs(lms[263].x - lms[33].x)
        if scale > best_scale:
            best, best_scale = i, scale
    return best, best_scale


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


def speak(text, urgent=False):
    """Say text out loud without blocking (Windows voice). Urgent messages interrupt."""
    global _speech_proc
    if not VOICE_ON or not sys.platform.startswith("win"):
        beep()
        return
    import subprocess
    if _speech_proc is not None and _speech_proc.poll() is None:
        if not urgent:
            return
        _speech_proc.terminate()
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
    """State alerts (phone, eyes, ...) + short one-off notices (posture, goal, ...)."""

    def __init__(self, say=speak):
        self.say = say
        self.state, self.since = None, 0.0
        self.alerted, self.last_alert = False, -1e9
        self.recover_until = 0.0
        self.notice, self.notice_until = None, 0.0

    def notify(self, text, color, voice, t, duration=4.0, urgent=False):
        self.notice, self.notice_until = (text, color), t + duration
        if voice:
            self.say(voice, urgent)

    def update(self, state, t):
        """Returns (banner text, BGR color) to draw, or None."""
        if state != self.state:
            if self.alerted and state == "FOCUSED":
                self.recover_until = t + 1.5
            self.state, self.since, self.alerted = state, t, False
        if ALERTS_ON and state in ALERTS:
            text, voice, delay = ALERTS[state]
            if t - self.since >= delay:
                if not self.alerted or t - self.last_alert >= ALERT_REPEAT_S:
                    self.say(voice, False)
                    self.alerted, self.last_alert = True, t
                return text, COLORS[state]
        if t < self.notice_until:
            return self.notice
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


# ================================================================== logging & accuracy
def ensure_header(path, header):
    """Create the CSV, or upgrade an older one to the new columns (old values are kept)."""
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        f.seek(0)
        old = next(csv.reader(f), [])
    if old != header:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


class Recorder:
    def __init__(self, subject):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.subject = subject
        self.start = datetime.now()
        safe = re.sub(r"[^\w-]+", "_", subject)[:30] or "General"
        self.log_path = os.path.join(LOG_DIR, f"session_{self.start:%Y%m%d_%H%M%S}_{safe}.csv")
        self.log_f = open(self.log_path, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_f)
        self.log.writerow(LOG_HEADER)
        self.last_sec = None
        self.sessions_path = os.path.join(LOG_DIR, "sessions.csv")
        ensure_header(self.sessions_path, SESSION_HEADER)

    def per_second(self, state, face, n_faces, yaw_dev, pitch_dev, blink, jaw, phone,
                   perclos, blink_rate, face_y_dev, scale_rel):
        sec = datetime.now().replace(microsecond=0)
        if sec != self.last_sec:
            self.last_sec = sec
            self.log.writerow([sec.isoformat(sep=" "), self.subject, state, int(face), n_faces,
                               round(yaw_dev, 1), round(pitch_dev, 1), round(blink, 2), round(jaw, 2),
                               int(phone), round(perclos, 3), round(blink_rate, 1),
                               round(face_y_dev, 3), round(scale_rel, 3)])

    def self_check(self, answer_focused, tracker_frac, window_s):
        path = os.path.join(LOG_DIR, "self_checks.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "you_said_focused", "tracker_focused_fraction",
                            "tracker_says_focused", "window_s"])
            w.writerow([datetime.now().isoformat(sep=" ", timespec="seconds"), int(answer_focused),
                        round(tracker_frac, 3), int(tracker_frac >= 0.5), round(window_s)])

    def close(self, logic, wellbeing, planner):
        self.log_f.close()
        t, e = logic.totals, logic.events
        with open(self.sessions_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                self.start.isoformat(sep=" ", timespec="seconds"),
                datetime.now().isoformat(sep=" ", timespec="seconds"), self.subject,
                round(logic.tracked / 60, 1), round(t["FOCUSED"] / 60, 1), round(logic.focus_pct, 1),
                round(t["DISTRACTED"] / 60, 1), round(t["DROWSY"] / 60, 1), round(t["PHONE"] / 60, 1),
                round(t["AWAY"] / 60, 1), e["distractions"], e["drowsy"], e["yawns"], e["phone"],
                planner.pomodoros, round(wellbeing.avg_perclos, 3), wellbeing.events["tired"],
                wellbeing.events["posture"], wellbeing.events["other_person"]])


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


# ================================================================== drawing
PANEL_W = 330


def _text(img, s, y, scale=0.6, color=(235, 235, 235), thick=1, x=18):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _center_text(img, s, y, scale, color, thick):
    (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    _text(img, s, y, scale, color, thick, x=max(8, (img.shape[1] - tw) // 2))


def draw(frame, logic, label, info, prompt, banner=None, phone_box=None, eyes_closed_s=0.0,
         subject="General", plan_status="", goal=None, wellbeing=None, t=0.0, planner=None):
    h, w = frame.shape[:2]
    panel = np.full((h, PANEL_W, 3), (32, 27, 24), np.uint8)
    col = COLORS.get(label, (200, 200, 200))
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 6)

    # ---- side panel
    cv2.rectangle(panel, (12, 14), (PANEL_W - 12, 62), col, -1)
    _text(panel, label, 48, 0.95, (20, 20, 20), 2, x=24)
    _text(panel, f"{subject[:16]}", 86, 0.55, (255, 255, 255), 1)
    _text(panel, plan_status, 106, 0.45, (200, 200, 200))
    _text(panel, "Focused", 128, 0.45, (170, 170, 170))
    _text(panel, fmt(logic.totals["FOCUSED"]), 164, 1.2, (255, 255, 255), 2)
    _text(panel, f"Tracked {fmt(logic.tracked)}  Focus {logic.focus_pct:3.0f}%", 188, 0.48)

    if goal is not None:
        today = goal.today_s(logic)
        frac = min(1.0, today / goal.goal_s) if goal.goal_s else 0
        _text(panel, f"Today {fmt(today)[:-3]} / {fmt(goal.goal_s)[:-3]}   Streak {goal.streak(logic)}d",
              212, 0.48)
        cv2.rectangle(panel, (18, 220), (PANEL_W - 18, 230), (60, 60, 60), -1)
        cv2.rectangle(panel, (18, 220), (18 + int((PANEL_W - 36) * frac), 230),
                      COLORS["GOAL"] if frac >= 1 else COLORS["FOCUSED"], -1)

    y = 256
    for s in ["DISTRACTED", "DROWSY", "PHONE", "AWAY"]:
        cv2.rectangle(panel, (18, y - 11), (30, y + 1), COLORS[s], -1)
        _text(panel, f"{s.title():<11}{fmt(logic.totals[s])}", y, 0.48, x=40)
        y += 22
    e = logic.events
    _text(panel, f"Distractions {e['distractions']}  Yawns {e['yawns']}  Phone {e['phone']}", y + 4, 0.45)
    if wellbeing is not None:
        _text(panel, f"Tired eyes (PERCLOS) {wellbeing.perclos * 100:3.0f}%", y + 26, 0.45,
              COLORS["DROWSY"] if wellbeing.perclos > PERCLOS_ALERT else (235, 235, 235))
        _text(panel, f"Blinks {wellbeing.blink_rate:3.0f}/min  Posture "
                     f"{'SLUMP' if wellbeing.slouching else 'ok'}", y + 46, 0.45,
              COLORS["WELLBEING"] if wellbeing.slouching else (235, 235, 235))

    ty = h - 58
    _text(panel, "Last 10 min", ty - 6, 0.42, (170, 170, 170))
    tl = list(logic.timeline)
    bw = (PANEL_W - 36) / 600
    cv2.rectangle(panel, (18, ty), (PANEL_W - 18, ty + 16), (60, 60, 60), -1)
    for i, s in enumerate(tl):
        x0 = int(18 + (600 - len(tl) + i) * bw)
        cv2.rectangle(panel, (x0, ty), (int(x0 + bw) + 1, ty + 16), COLORS[s], -1)
    _text(panel, "P pause  B break  C calib  Q quit", h - 14, 0.45, (150, 150, 150))

    # ---- camera overlays
    if info:
        _text(frame, info, h - 14, 0.5, (255, 255, 255), 1, x=12)
    if label == "CALIBRATING":
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        _text(frame, "Look at your book/screen as you normally study", 38, 0.6,
              COLORS["CALIBRATING"], 2, x=12)
    if phone_box is not None:
        x, yb, bw_, bh_ = phone_box
        cv2.rectangle(frame, (x, yb), (x + bw_, yb + bh_), COLORS["PHONE"], 3)
        _text(frame, "phone", yb - 8 if yb > 20 else yb + 20, 0.6, COLORS["PHONE"], 2, x=x)
    if eyes_closed_s > 0.3:
        _text(frame, f"Eyes closed {eyes_closed_s:.1f}s", 100, 0.8, COLORS["DROWSY"], 2, x=12)

    if label == "BREAK" and planner is not None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (60, 40, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        _center_text(frame, "BREAK TIME", h // 2 - 50, 1.4, COLORS["BREAK"], 3)
        _center_text(frame, fmt(max(0, planner.break_end - t))[2:], h // 2 + 20, 2.2, (255, 255, 255), 4)
        _center_text(frame, "Stand up, stretch, drink water", h // 2 + 70, 0.7, (230, 230, 230), 1)
        _center_text(frame, "Press B to end the break early", h // 2 + 100, 0.55, (180, 180, 180), 1)
    elif label == "EYE REST" and planner is not None:
        cv2.rectangle(frame, (0, h // 2 - 70), (w, h // 2 + 70), (40, 30, 10), -1)
        _center_text(frame, "EYE REST: look ~6 m away", h // 2 - 20, 0.95, COLORS["EYE REST"], 2)
        _center_text(frame, f"{max(0, planner.eye_rest_until - t):.0f} s", h // 2 + 40, 1.6, (255, 255, 255), 3)

    if banner:
        msg, bcol = banner
        steady = bcol in (COLORS["FOCUSED"], COLORS["GOAL"])
        if steady or int(time.time() * 3) % 2 == 0:
            cv2.rectangle(frame, (0, 0), (w, 70), bcol, -1)
            _center_text(frame, msg, 47, 0.95, (255, 255, 255), 3)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), bcol, 14)
    if prompt:
        cv2.rectangle(frame, (0, h // 2 - 50), (w, h // 2 + 50), (0, 0, 0), -1)
        _text(frame, prompt, h // 2 - 8, 0.75, (0, 230, 255), 2, x=20)
        _text(frame, "Press  Y = yes, focused    N = no", h // 2 + 28, 0.65, (255, 255, 255), 1, x=20)
    return np.hstack([frame, panel])


# ================================================================== main
def ask_subject():
    try:
        s = input("Subject for this session (press Enter for 'General'): ").strip()
    except (EOFError, OSError):
        s = ""
    return s or "General"


def main():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    subject = ask_subject()
    download(FACE_MODEL, FACE_URL)
    face_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=2,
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
    logic, rec = FocusLogic(), Recorder(subject)
    wellbeing, alerts = Wellbeing(), AlertManager()
    planner = StudyPlanner(say=speak)
    goal = DailyGoal(rec.sessions_path)
    win = "Study Focus Tracker"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    paused, frame_no, last_ts, phone_now = False, 0, 0, False
    phone_hits, phone_box = 0, None
    pending_key = 255
    t0 = time.time()
    logic.start_calibration(0.0)
    check_due = SELF_CHECK_MIN * 60 if SELF_CHECK_MIN else None
    window_focus_start, window_tracked_start = 0.0, 0.0
    prompt_since = None

    print(f"Subject: {subject}. Look at your study material for 5 s to calibrate. "
          "Press Q in the window to finish.")
    while True:
        frame, is_new = stream.latest()
        k = cv2.waitKey(1) & 0xFF
        if k != 255:
            pending_key = k                          # don't lose key presses between frames
        if frame is None or not is_new:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        key, pending_key = pending_key, 255
        if ord("A") <= key <= ord("Z"):
            key += 32
        frame = cv2.flip(frame, 1)
        t = time.time() - t0
        frame_no += 1

        ts = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = ts
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = face_lm.detect_for_video(mp_img, ts)

        n_faces = len(res.face_landmarks)
        face = n_faces > 0
        yaw = pitch = blink = jaw = 0.0
        face_y = face_scale = None
        if face:
            i, face_scale = main_face_index(res.face_landmarks)
            lms = res.face_landmarks[i]
            face_y = lms[1].y
            if res.facial_transformation_matrixes:
                yaw, pitch = head_angles(res.facial_transformation_matrixes[i])
            bs = {c.category_name: c.score for c in res.face_blendshapes[i]} if res.face_blendshapes else {}
            blink = (bs.get("eyeBlinkLeft", 0) + bs.get("eyeBlinkRight", 0)) / 2
            jaw = bs.get("jawOpen", 0)
            hgt, wid = frame.shape[:2]
            for j in (33, 133, 362, 263, 13, 14, 61, 291, 1):
                p = lms[j]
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
            phone_now = phone_hits >= 2              # 2 detections in a row = real phone

        # ---- breaks / eye rest decide whether time is counted
        counting_before = not paused and not logic.calibrating and planner.mode == "STUDY"
        planner.update(t, logic, counting_before)
        in_break = planner.mode == "BREAK"
        eye_rest = planner.eye_rest_active(t)
        label = logic.update(t, face, yaw, pitch, blink, jaw, phone_now,
                             paused or in_break or eye_rest, face_y, face_scale)
        if not paused and in_break:
            label = "BREAK"
        elif not paused and eye_rest and label == "PAUSED":
            label = "EYE REST"
        counting = label in STATES

        # ---- wellbeing (tiredness, posture, other person)
        for kind, text, voice in wellbeing.update(t, logic, face, blink, face_y, face_scale, n_faces, counting):
            alerts.notify(text, COLORS["WELLBEING"], voice, t)
        if goal.just_reached(logic):
            alerts.notify("DAILY GOAL REACHED!  Well done", COLORS["GOAL"],
                          "Congratulations! You reached today's study goal.", t, duration=6, urgent=True)

        yaw_dev, pitch_dev = yaw - logic.base_yaw, pitch - logic.base_pitch
        fy_dev = (face_y - logic.base_face_y) if (face_y is not None and logic.base_face_y is not None) else 0.0
        sc_rel = (face_scale / logic.base_scale) if (face_scale and logic.base_scale) else 1.0
        if counting:
            rec.per_second(label, face, n_faces, yaw_dev, pitch_dev, blink, jaw, phone_now,
                           wellbeing.perclos, wellbeing.blink_rate, fy_dev, sc_rel)

        # ---- self-check ("ground truth" for accuracy and ML)
        prompt = None
        if check_due is not None and counting:
            if prompt_since is None and logic.tracked >= check_due:
                prompt_since = t
                beep()
            if prompt_since is not None:
                prompt = f"Were you focused in the last {SELF_CHECK_MIN} min?"
                answer = {ord("y"): True, ord("n"): False}.get(key)
                if answer is not None or t - prompt_since > SELF_CHECK_TIMEOUT_S:
                    win_tracked = logic.tracked - window_tracked_start
                    win_focus = logic.totals["FOCUSED"] - window_focus_start
                    if answer is not None and win_tracked > 0:
                        rec.self_check(answer, win_focus / win_tracked, win_tracked)
                    window_tracked_start, window_focus_start = logic.tracked, logic.totals["FOCUSED"]
                    check_due = logic.tracked + SELF_CHECK_MIN * 60
                    prompt_since = None

        info = (f"yaw {yaw_dev:+.0f} pitch {pitch_dev:+.0f} eyes {blink:.2f} mouth {jaw:.2f}"
                + (f"  faces {n_faces}" if n_faces > 1 else "")
                + ("  PHONE" if phone_now else "")) if face else "no face"
        if counting:
            banner = alerts.update(label, t)
        else:                                        # breaks etc.: only one-off notices (e.g. goal)
            banner = alerts.notice if t < alerts.notice_until else None
        eyes_s = (t - logic.closed_since) if (counting and face and logic.closed_since) else 0.0
        cv2.imshow(win, draw(frame, logic, label, info, prompt, banner,
                             phone_box if (phone_now and counting) else None, eyes_s,
                             subject, planner.status(t, logic), goal, wellbeing, t, planner))

        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("b"):
            planner.toggle_break(t, logic)
        if key == ord("c"):
            logic.start_calibration(t)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    stream.stop()
    cv2.destroyAllWindows()
    rec.close(logic, wellbeing, planner)

    # ---- final report
    e, we = logic.events, wellbeing.events
    print("\n========== Session report ==========")
    print(f"Subject      : {subject}")
    print(f"Tracked time : {fmt(logic.tracked)}")
    print(f"Focused      : {fmt(logic.totals['FOCUSED'])}  ({logic.focus_pct:.0f}%)")
    for s in ["DISTRACTED", "DROWSY", "PHONE", "AWAY"]:
        print(f"{s.title():<13}: {fmt(logic.totals[s])}")
    print(f"Events       : {e['distractions']} distractions, {e['drowsy']} drowsy, "
          f"{e['yawns']} yawns, {e['phone']} phone")
    print(f"Pomodoros    : {planner.pomodoros}")
    print(f"Wellbeing    : avg PERCLOS {wellbeing.avg_perclos * 100:.0f}%, {we['tired']} tired, "
          f"{we['posture']} posture, {we['other_person']} other-person alerts")
    print(f"Today        : {fmt(goal.today_s(logic))} of {fmt(goal.goal_s)} goal  ·  streak {goal.streak(logic)} day(s)")
    acc = accuracy_report()
    if acc:
        print(f"\nAccuracy vs. your self-checks (all sessions, n={acc['n']}):")
        print(f"  accuracy {acc['accuracy']:.2f}   precision {acc['precision']:.2f}   "
              f"recall {acc['recall']:.2f}   F1 {acc['f1']:.2f}")
        print(f"  (TP {acc['tp']}, TN {acc['tn']}, FP {acc['fp']}, FN {acc['fn']}) — "
              "needs ~30+ answers, with some 'N', to mean much.")
    print(f"\nLogs saved in: {LOG_DIR}")
    print("Charts: python focus_dashboard.py    ML model: python train_focus_model.py")


if __name__ == "__main__":
    main()
