import glob
import os
import sys

import numpy as np
import pandas as pd

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "focus_logs")
STATES = ["FOCUSED", "DISTRACTED", "DROWSY", "PHONE", "AWAY"]
MIN_EXAMPLES = 10


def load_seconds():
    frames = []
    for p in sorted(glob.glob(os.path.join(LOG_DIR, "session_*.csv"))):
        try:
            frames.append(pd.read_csv(p))
        except Exception as err:
            print("skip", p, err)
    if not frames:
        raise SystemExit("No session logs found. Run study_focus_tracker.py first.")
    s = pd.concat(frames, ignore_index=True)
    s["time"] = pd.to_datetime(s["time"], errors="coerce")
    s = s.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    for c in ["face", "n_faces", "yaw_dev", "pitch_dev", "eyes_closed", "mouth_open", "phone",
              "perclos", "blink_rate", "face_y_dev", "face_scale_rel"]:
        s[c] = pd.to_numeric(s[c], errors="coerce") if c in s else np.nan
    return s


def window_features(w):
    """Summarise one self-check window (rows = seconds) into a feature dict."""
    f = {}
    n = len(w)
    for st in STATES:
        f[f"share_{st.lower()}"] = (w["state"] == st).mean()
    f["state_switches_per_min"] = (w["state"] != w["state"].shift()).sum() / max(1, n / 60)
    face = w[w["face"] == 1]
    for col in ["yaw_dev", "pitch_dev"]:
        v = face[col]
        f[f"{col}_abs_mean"] = v.abs().mean()
        f[f"{col}_std"] = v.std()
    head = face[["yaw_dev", "pitch_dev"]].diff().abs().sum(axis=1)
    f["head_motion_mean"] = head.mean()
    f["eyes_closed_mean"] = face["eyes_closed"].mean()
    f["eyes_closed_std"] = face["eyes_closed"].std()
    f["perclos_mean"] = face["perclos"].mean()
    f["blink_rate_mean"] = face["blink_rate"].mean()
    f["mouth_open_mean"] = face["mouth_open"].mean()
    f["yawn_share"] = (face["mouth_open"] > 0.55).mean() if len(face) else np.nan
    f["phone_share"] = w["phone"].mean()
    f["face_present_share"] = w["face"].mean()
    f["other_person_share"] = (w["n_faces"] >= 2).mean()
    f["face_y_dev_mean"] = face["face_y_dev"].mean()
    f["face_scale_rel_mean"] = face["face_scale_rel"].mean()
    f["seconds"] = n
    return f


def build_dataset():
    path = os.path.join(LOG_DIR, "self_checks.csv")
    if not os.path.exists(path):
        raise SystemExit("No self_checks.csv yet. Answer the Y/N prompts in the tracker first.")
    checks = pd.read_csv(path)
    checks["time"] = pd.to_datetime(checks["time"], errors="coerce")
    checks = checks.dropna(subset=["time"])
    sec = load_seconds()
    rows = []
    for c in checks.itertuples():
        # window_s counts tracked time only; allow extra wall-clock time for pauses/breaks
        start = c.time - pd.Timedelta(seconds=float(c.window_s) * 1.5 + 30)
        w = sec[(sec["time"] > start) & (sec["time"] <= c.time)].tail(int(c.window_s))
        if len(w) < 30:
            continue
        f = window_features(w)
        f["label"] = int(c.you_said_focused)
        f["baseline"] = int(c.tracker_says_focused)
        f["day"] = c.time.date().isoformat()
        rows.append(f)
    return pd.DataFrame(rows)


def evaluate(df):
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = [c for c in df.columns if c not in ("label", "baseline", "day")]
    X, y = df[feats].astype(float).values, df["label"].values
    # drop features that are empty for every example (e.g. old logs without those columns)
    keep = ~np.all(np.isnan(X), axis=0)
    feats = [f for f, k in zip(feats, keep) if k]
    X = X[:, keep]

    days = df["day"].values
    n_days = len(set(days))
    if n_days >= 3:
        cv = GroupKFold(n_splits=min(5, n_days))
        splits = list(cv.split(X, y, groups=days))
        how = f"GroupKFold by day ({min(5, n_days)} folds, {n_days} days) - whole days held out"
    else:
        k = int(min(5, np.bincount(y).min()))
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
        splits = list(cv.split(X, y))
        how = (f"StratifiedKFold ({k} folds) - only {n_days} day(s) of data, so neighbouring windows "
               "may leak; collect data on 3+ days for a stricter test")

    models = {
        "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                              class_weight="balanced", random_state=0)),
    }

    def scores(y_true, y_pred, y_prob=None):
        out = dict(accuracy=accuracy_score(y_true, y_pred),
                   balanced_acc=balanced_accuracy_score(y_true, y_pred),
                   f1=f1_score(y_true, y_pred, zero_division=0))
        out["roc_auc"] = (roc_auc_score(y_true, y_prob)
                          if y_prob is not None and len(set(y_true)) == 2 else np.nan)
        return out

    results = {"Baseline (tracker rules)": scores(y, df["baseline"].values,
                                                  df["share_focused"].values)}
    for name, model in models.items():
        pred, prob = np.zeros_like(y), np.zeros(len(y), dtype=float)
        for tr, te in splits:
            if len(set(y[tr])) < 2:            # a fold with one class can't be trained
                pred[te] = y[tr][0]; prob[te] = float(y[tr][0]); continue
            m = clone(model).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
            prob[te] = m.predict_proba(X[te])[:, 1]
        results[name] = scores(y, pred, prob)

    best = max(models, key=lambda m: (results[m]["balanced_acc"], results[m]["f1"]))
    final = clone(models[best]).fit(X, y)
    return results, how, best, final, feats


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    df = build_dataset()
    n = len(df)
    if n == 0:
        raise SystemExit("No self-checks could be matched to session logs yet.")
    counts = df["label"].value_counts().to_dict()
    print(f"Examples: {n}   (focused: {counts.get(1, 0)}, not focused: {counts.get(0, 0)}), "
          f"days: {df['day'].nunique()}")
    if n < MIN_EXAMPLES or len(counts) < 2:
        raise SystemExit(f"Need at least {MIN_EXAMPLES} self-checks with BOTH 'Y' and 'N' answers. Keep studying!")

    results, how, best, model, feats = evaluate(df)
    print(f"\nEvaluation: {how}\n")
    table = pd.DataFrame(results).T[["accuracy", "balanced_acc", "f1", "roc_auc"]]
    print(table.round(3).to_string())
    print(f"\nBest model: {best}")

    # what matters most
    est = model.steps[-1][1]
    if hasattr(est, "feature_importances_"):
        imp = pd.Series(est.feature_importances_, index=feats)
        label = "importance"
    else:
        imp = pd.Series(np.abs(est.coef_[0]), index=feats)
        label = "|coefficient| (standardised)"
    print(f"\nTop features ({label}):")
    print(imp.sort_values(ascending=False).head(8).round(3).to_string())

    import joblib
    out = os.path.join(LOG_DIR, "focus_model.joblib")
    joblib.dump({"model": model, "features": feats, "name": best}, out)
    table.round(4).to_csv(os.path.join(LOG_DIR, "model_results.csv"))
    df.to_csv(os.path.join(LOG_DIR, "model_dataset.csv"), index=False)
    print(f"\nSaved: {out}\n       model_results.csv, model_dataset.csv (for your paper / further analysis)")
    if n < 30:
        print("\nNote: fewer than 30 examples - these numbers will change a lot as you add data.")


if __name__ == "__main__":
    main()
