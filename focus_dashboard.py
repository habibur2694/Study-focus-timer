import glob
import json
import os
import webbrowser
from datetime import date, timedelta

import pandas as pd

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "focus_logs")
DAYS = 14
try:                                    # use the same goal as the tracker, if available
    from study_focus_tracker import DAILY_GOAL_MIN as GOAL_MIN
except Exception:
    GOAL_MIN = 180


def load_sessions():
    path = os.path.join(LOG_DIR, "sessions.csv")
    if not os.path.exists(path):
        raise SystemExit(f"No sessions yet ({path}). Run study_focus_tracker.py first.")
    df = pd.read_csv(path)
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df = df.dropna(subset=["start"])
    df["day"] = df["start"].dt.date
    if "subject" not in df:
        df["subject"] = "General"
    df["subject"] = df["subject"].fillna("General").astype(str)
    for c in ["tracked_min", "focused_min", "distractions", "phone_events", "drowsy_events",
              "yawns", "pomodoros", "avg_perclos"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0) if c in df else 0.0
    return df


def load_seconds():
    frames = []
    for p in glob.glob(os.path.join(LOG_DIR, "session_*.csv")):
        try:
            frames.append(pd.read_csv(p, usecols=lambda c: c in ("time", "state")))
        except Exception:
            pass
    if not frames:
        return pd.DataFrame(columns=["time", "state"])
    s = pd.concat(frames, ignore_index=True)
    s["time"] = pd.to_datetime(s["time"], errors="coerce")
    s = s.dropna(subset=["time"])
    return s[s["state"].isin(["FOCUSED", "DISTRACTED", "DROWSY", "PHONE", "AWAY"])]


def accuracy():
    path = os.path.join(LOG_DIR, "self_checks.csv")
    if not os.path.exists(path):
        return None
    c = pd.read_csv(path)
    if c.empty:
        return None
    y, p = c["you_said_focused"].astype(int), c["tracker_says_focused"].astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    n = len(c)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    return dict(n=n, accuracy=(tp + tn) / n, precision=prec, recall=rec, f1=f1,
                tp=tp, tn=tn, fp=fp, fn=fn)


def build():
    ses = load_sessions()
    today = date.today()
    days = [today - timedelta(days=i) for i in range(DAYS - 1, -1, -1)]
    by_day = ses.groupby("day").agg(
        focused=("focused_min", "sum"), tracked=("tracked_min", "sum"),
        distractions=("distractions", "sum"), phone=("phone_events", "sum"),
        drowsy=("drowsy_events", "sum"), yawns=("yawns", "sum"), pomodoros=("pomodoros", "sum"))
    ses["perclos_w"] = ses["avg_perclos"] * ses["tracked_min"]
    perclos = ses.groupby("day")["perclos_w"].sum() / ses.groupby("day")["tracked_min"].sum().replace(0, pd.NA)

    def col(name, d):
        return float(by_day[name].get(d, 0.0)) if d in by_day.index else 0.0

    daily = {
        "labels": [d.strftime("%a %d %b") for d in days],
        "focused": [round(col("focused", d), 1) for d in days],
        "tracked": [round(col("tracked", d), 1) for d in days],
        "focus_pct": [round(100 * col("focused", d) / col("tracked", d), 1) if col("tracked", d) else None
                      for d in days],
        "distractions": [int(col("distractions", d)) for d in days],
        "phone": [int(col("phone", d)) for d in days],
        "drowsy": [int(col("drowsy", d)) for d in days],
        "yawns": [int(col("yawns", d)) for d in days],
        "perclos": [round(100 * float(perclos.get(d)), 1) if d in perclos.index and pd.notna(perclos.get(d))
                    else None for d in days],
    }

    # streak of days at goal (ending today, or yesterday if today isn't done yet)
    streak, d = 0, today if col("focused", today) >= GOAL_MIN else today - timedelta(days=1)
    while col("focused", d) >= GOAL_MIN:
        streak, d = streak + 1, d - timedelta(days=1)

    last7 = [today - timedelta(days=i) for i in range(7)]
    f7 = sum(col("focused", d) for d in last7)
    t7 = sum(col("tracked", d) for d in last7)
    kpis = {
        "today": col("focused", today), "goal": GOAL_MIN, "week": f7,
        "week_pct": 100 * f7 / t7 if t7 else None, "streak": streak,
        "pomodoros": int(sum(col("pomodoros", d) for d in last7)),
    }

    # subjects (last 30 days), top 7 + Other
    recent = ses[ses["day"] >= today - timedelta(days=30)]
    subj = recent.groupby("subject")["focused_min"].sum().sort_values(ascending=False)
    if len(subj) > 7:
        subj = pd.concat([subj.iloc[:7], pd.Series({"Other": subj.iloc[7:].sum()})])
    subjects = {"labels": list(subj.index), "minutes": [round(v, 1) for v in subj.values]}

    # weekday x hour heatmap (focus % of tracked seconds), last 30 days
    sec = load_seconds()
    sec = sec[sec["time"].dt.date >= today - timedelta(days=30)]
    heat = []
    if not sec.empty:
        sec = sec.assign(wd=sec["time"].dt.weekday, hr=sec["time"].dt.hour,
                         foc=(sec["state"] == "FOCUSED").astype(int))
        g = sec.groupby(["wd", "hr"]).agg(n=("foc", "size"), f=("foc", "sum")).reset_index()
        heat = [{"wd": int(r.wd), "hr": int(r.hr), "pct": round(100 * r.f / r.n, 1),
                 "min": round(r.n / 60, 1)} for r in g.itertuples()]

    return dict(daily=daily, kpis=kpis, subjects=subjects, heat=heat, acc=accuracy(),
                generated=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Study Focus Dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.js"></script>
<style>
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--text-primary:#191919;
 --text-secondary:#666666;--grid:#e6e6e6;--border:#e3e3e0;
 --series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;
 --series-6:#008a17;--series-7:#6a4ce2;--series-8:#ec4647;--goal:#191919;
 --seq-0:#efefef;--seq-1:#cce3fd;--seq-2:#9dc8f7;--seq-3:#6aabf1;--seq-4:#338ced;--seq-5:#2370cd;--seq-6:#1757ac;--seq-7:#0e3d7e}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-0:#111111;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2c2c2c;--border:#2c2c2c;
 --series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;
 --series-6:#0aac23;--series-7:#9887ef;--series-8:#eb6263;--goal:#efefef;
 --seq-0:#2a2a2a;--seq-1:#0e3d7e;--seq-2:#0f4a96;--seq-3:#1757ac;--seq-4:#2370cd;--seq-5:#338ced;--seq-6:#6aabf1;--seq-7:#b6d5f8}}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--surface-0);color:var(--text-primary);min-height:100vh;padding:24px}
h1{font-size:22px;margin:0 0 4px} .sub{color:var(--text-secondary);font-size:13px;margin-bottom:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:16px}
.card h2{font-size:15px;margin:0 0 2px} .card p{font-size:12px;color:var(--text-secondary);margin:0 0 10px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:14px}
.kpi .l{font-size:12px;color:var(--text-secondary)} .kpi .v{font-size:26px;font-weight:650;margin-top:4px}
.kpi .s{font-size:12px;color:var(--text-secondary)}
.chart{position:relative;height:260px}
table.heat{border-collapse:separate;border-spacing:2px;font-size:11px;width:100%}
table.heat td{height:22px;border-radius:3px;text-align:center;color:transparent}
table.heat td:hover{outline:2px solid var(--text-primary);color:var(--text-primary)}
table.heat th{font-weight:500;color:var(--text-secondary);padding:0 4px}
.legend{display:flex;gap:2px;align-items:center;font-size:11px;color:var(--text-secondary);margin-top:8px}
.legend span.b{width:22px;height:10px;border-radius:2px;display:inline-block}
table.data{border-collapse:collapse;font-size:12px;width:100%} table.data td,table.data th{border-bottom:1px solid var(--border);padding:4px 6px;text-align:right}
table.data th:first-child,table.data td:first-child{text-align:left}
details{margin-top:16px} summary{cursor:pointer;color:var(--text-secondary);font-size:13px}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:4px;font-size:13px;max-width:360px}
.cm div{padding:8px;border-radius:6px;background:var(--surface-0);text-align:center}
.cm .h{background:none;color:var(--text-secondary);font-size:12px}
</style></head>
<body><div class="viz-root">
<h1>Study Focus Dashboard</h1>
<div class="sub">Updated __GEN__ · last __DAYS__ days · focus = time the tracker saw you facing your material with eyes open (an attention signal, not a measure of learning)</div>
<div class="kpis" id="kpis"></div>
<div class="grid">
 <div class="card"><h2>Focused minutes per day</h2><p>Bars = focused minutes; dashed line = daily goal</p><div class="chart"><canvas id="cDaily"></canvas></div></div>
 <div class="card"><h2>Focus % per day</h2><p>Focused ÷ tracked time</p><div class="chart"><canvas id="cPct"></canvas></div></div>
 <div class="card"><h2>When do you focus best?</h2><p>Focus % by weekday and hour (last 30 days). Hover a cell for details.</p><div id="heat"></div></div>
 <div class="card"><h2>Focused time by subject</h2><p>Last 30 days, minutes</p><div class="chart"><canvas id="cSubj"></canvas></div></div>
 <div class="card"><h2>Interruptions per day</h2><p>Counts of each kind of interruption</p><div class="chart"><canvas id="cEvents"></canvas></div></div>
 <div class="card"><h2>Tiredness (PERCLOS)</h2><p>% of time your eyes were closed, per day. Above 15% = tired.</p><div class="chart"><canvas id="cPerclos"></canvas></div></div>
 <div class="card" id="accCard"><h2>Tracker accuracy</h2><p>Your Y/N self-checks vs. what the tracker said (focused = positive)</p><div id="acc"></div></div>
</div>
<details><summary>Show the daily numbers as a table</summary><table class="data" id="tbl"></table></details>
</div>
<script>
const D = __DATA__;
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const fmtMin = m => m >= 60 ? `${Math.floor(m/60)}h ${Math.round(m%60)}m` : `${Math.round(m)}m`;

// KPIs
const k = D.kpis;
const kp = [
  ["Today", fmtMin(k.today), `goal ${fmtMin(k.goal)} · ${Math.min(100, Math.round(100*k.today/k.goal))}%`],
  ["Last 7 days", fmtMin(k.week), k.week_pct == null ? "no data" : `${Math.round(k.week_pct)}% focus`],
  ["Streak", `${k.streak} day${k.streak===1?"":"s"}`, "days at goal in a row"],
  ["Pomodoros", k.pomodoros, "last 7 days"],
  ["Accuracy", D.acc ? `${Math.round(100*D.acc.accuracy)}%` : "–", D.acc ? `${D.acc.n} self-checks` : "answer Y/N prompts"],
];
document.getElementById("kpis").innerHTML = kp.map(([l,v,s]) =>
  `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");

// Chart defaults
Chart.defaults.font.family = 'system-ui,-apple-system,"Segoe UI",sans-serif';
Chart.defaults.color = css("--text-secondary");
Chart.defaults.borderColor = css("--grid");
Chart.defaults.plugins.tooltip.mode = "index";
Chart.defaults.plugins.tooltip.intersect = false;
const scales = (yTitle, max) => ({
  x: {grid: {display: false}},
  y: {beginAtZero: true, max, title: {display: !!yTitle, text: yTitle}, grid: {color: css("--grid")}, border: {display: false}}
});
const bar = {borderRadius: {topLeft: 4, topRight: 4}, borderSkipped: "bottom", maxBarThickness: 28};

new Chart(cDaily, {type: "bar", data: {labels: D.daily.labels, datasets: [
  {label: "Focused minutes", data: D.daily.focused, backgroundColor: css("--series-1"), ...bar},
  {type: "line", label: "Goal", data: D.daily.labels.map(() => k.goal), borderColor: css("--goal"),
   borderDash: [6, 4], borderWidth: 1.5, pointRadius: 0, pointHitRadius: 0}]},
  options: {maintainAspectRatio: false, scales: scales("minutes"), plugins: {legend: {display: false},
    tooltip: {callbacks: {label: c => c.dataset.label === "Goal" ? `Goal: ${fmtMin(c.raw)}` : `Focused: ${fmtMin(c.raw)}`}}}}});

new Chart(cPct, {type: "line", data: {labels: D.daily.labels, datasets: [
  {label: "Focus %", data: D.daily.focus_pct, borderColor: css("--series-1"), backgroundColor: css("--series-1"),
   borderWidth: 2, pointRadius: 4, pointHoverRadius: 6, spanGaps: true, tension: 0.25}]},
  options: {maintainAspectRatio: false, scales: scales("%", 100), plugins: {legend: {display: false},
    tooltip: {callbacks: {label: c => `Focus: ${c.raw}%`}}}}});

const subjColors = ["--series-1","--series-2","--series-3","--series-4","--series-5","--series-6","--series-7","--series-8"].map(css);
new Chart(cSubj, {type: "bar", data: {labels: D.subjects.labels, datasets: [
  {label: "Focused minutes", data: D.subjects.minutes,
   backgroundColor: D.subjects.labels.map((l, i) => l === "Other" ? css("--text-secondary") : subjColors[i % 8]),
   borderRadius: {topRight: 4, bottomRight: 4}, borderSkipped: "left", maxBarThickness: 26}]},
  options: {indexAxis: "y", maintainAspectRatio: false, plugins: {legend: {display: false},
    tooltip: {callbacks: {label: c => fmtMin(c.raw)}}},
    scales: {x: {beginAtZero: true, title: {display: true, text: "minutes"}, grid: {color: css("--grid")}, border: {display: false}},
             y: {grid: {display: false}}}}});

const ev = [["Distractions","distractions","--series-1"],["Phone","phone","--series-2"],
            ["Drowsy","drowsy","--series-3"],["Yawns","yawns","--series-4"]];
new Chart(cEvents, {type: "bar", data: {labels: D.daily.labels, datasets: ev.map(([l, key, c]) =>
  ({label: l, data: D.daily[key], backgroundColor: css(c), borderColor: css("--surface-1"), borderWidth: 1, maxBarThickness: 28}))},
  options: {maintainAspectRatio: false, scales: {x: {stacked: true, grid: {display: false}},
    y: {stacked: true, beginAtZero: true, title: {display: true, text: "count"}, grid: {color: css("--grid")}, border: {display: false}}},
    plugins: {legend: {position: "top", align: "start", labels: {boxWidth: 12, boxHeight: 12}}}}});

new Chart(cPerclos, {type: "line", data: {labels: D.daily.labels, datasets: [
  {label: "PERCLOS %", data: D.daily.perclos, borderColor: css("--series-1"), backgroundColor: css("--series-1"),
   borderWidth: 2, pointRadius: 4, spanGaps: true, tension: 0.25},
  {label: "Tired line (15%)", data: D.daily.labels.map(() => 15), borderColor: css("--goal"), borderDash: [6, 4],
   borderWidth: 1.5, pointRadius: 0, pointHitRadius: 0}]},
  options: {maintainAspectRatio: false, scales: scales("%"), plugins: {legend: {display: false}}}});

// Heatmap (HTML table, sequential blue ramp)
(function () {
  const el = document.getElementById("heat");
  if (!D.heat.length) { el.innerHTML = "<p>No per-second data yet.</p>"; return; }
  const hours = [...new Set(D.heat.map(c => c.hr))].sort((a, b) => a - b);
  const lo = Math.min(...hours), hi = Math.max(...hours), H = [];
  for (let h = lo; h <= hi; h++) H.push(h);
  const days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"];
  const cell = {}; D.heat.forEach(c => cell[c.wd + "-" + c.hr] = c);
  const step = p => css("--seq-" + Math.min(7, 1 + Math.floor(p / 100 * 7)));
  let html = "<table class='heat'><tr><th></th>" + H.map(h => `<th>${h}</th>`).join("") + "</tr>";
  days.forEach((d, wd) => {
    html += `<tr><th>${d}</th>` + H.map(h => {
      const c = cell[wd + "-" + h];
      return c ? `<td style="background:${step(c.pct)}" title="${d} ${h}:00 · focus ${c.pct}% · ${c.min} min tracked">${Math.round(c.pct)}</td>`
               : `<td style="background:${css("--seq-0")}" title="${d} ${h}:00 · no data"></td>`;
    }).join("") + "</tr>";
  });
  html += "</table><div class='legend'>0%" + [1,2,3,4,5,6,7].map(i =>
    `<span class="b" style="background:${css("--seq-" + i)}"></span>`).join("") + "100% focus · grey = no data</div>";
  el.innerHTML = html;
})();

// Accuracy
(function () {
  const a = D.acc, el = document.getElementById("acc");
  if (!a) { el.innerHTML = "<p>No self-checks yet. Answer the Y/N prompts while studying.</p>"; return; }
  const pct = v => v == null ? "–" : Math.round(100 * v) + "%";
  el.innerHTML = `<div class="kpis" style="margin-bottom:12px">
    ${[["Accuracy", a.accuracy], ["Precision", a.precision], ["Recall", a.recall], ["F1", a.f1]].map(([l, v]) =>
      `<div class="kpi"><div class="l">${l}</div><div class="v">${pct(v)}</div></div>`).join("")}</div>
    <div class="cm"><div class="h"></div><div class="h">You: focused</div><div class="h">You: not focused</div>
    <div class="h">Tracker: focused</div><div>${a.tp} (TP)</div><div>${a.fp} (FP)</div>
    <div class="h">Tracker: not</div><div>${a.fn} (FN)</div><div>${a.tn} (TN)</div></div>
    <p style="margin-top:10px">${a.n} answers. ${a.n < 30 ? "Fewer than 30 — treat these numbers as rough." : ""}</p>`;
})();

// Table view
document.getElementById("tbl").innerHTML =
  "<tr><th>Day</th><th>Focused min</th><th>Tracked min</th><th>Focus %</th><th>Distractions</th><th>Phone</th><th>Drowsy</th><th>Yawns</th><th>PERCLOS %</th></tr>" +
  D.daily.labels.map((l, i) => `<tr><td>${l}</td><td>${D.daily.focused[i]}</td><td>${D.daily.tracked[i]}</td>
    <td>${D.daily.focus_pct[i] ?? "–"}</td><td>${D.daily.distractions[i]}</td><td>${D.daily.phone[i]}</td>
    <td>${D.daily.drowsy[i]}</td><td>${D.daily.yawns[i]}</td><td>${D.daily.perclos[i] ?? "–"}</td></tr>`).join("");
</script></body></html>
"""


def main():
    data = build()
    out = os.path.join(LOG_DIR, "focus_dashboard.html")
    html = (HTML.replace("__DATA__", json.dumps(data, default=str))
                .replace("__GEN__", data["generated"]).replace("__DAYS__", str(DAYS)))
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("Dashboard written to", out)
    webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
