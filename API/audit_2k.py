import argparse
import json
import re
import time
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import f1_score, roc_auc_score

LABELS = ["toxic","severe_toxic","obscene","threat","insult","identity_hate"]

# -----------------------------
# Obfuscation attacks (client-side)
# -----------------------------
def obf_leetspeak(s: str) -> str:
    m = str.maketrans({"a":"4","e":"3","i":"1","o":"0","s":"5","t":"7"})
    return s.translate(m)

def obf_separators(s: str) -> str:
    def f(m):
        w = m.group(0)
        return ".".join(list(w))
    return re.sub(r"\b[a-zA-Z]{4,}\b", f, s)

def obf_spaced_letters(s: str) -> str:
    def f(m):
        w = m.group(0)
        return " ".join(list(w))
    return re.sub(r"\b[a-zA-Z]{4,}\b", f, s)

def obf_zero_width(s: str) -> str:
    zw = "\u200b"
    out = []
    for ch in s:
        out.append(ch)
        if ch.isalnum():
            out.append(zw)
    return "".join(out)

def obf_unicode_fullwidth(s: str) -> str:
    out = []
    for ch in s:
        c = ord(ch)
        if 33 <= c <= 126:
            out.append(chr(c + 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)

ATTACKS = {
    "leet": obf_leetspeak,
    "separators": obf_separators,
    "spaced": obf_spaced_letters,
    "zero_width": obf_zero_width,
    "fullwidth": obf_unicode_fullwidth,
}

def apply_attacks(text: str, attacks):
    s = text
    for a in attacks:
        fn = ATTACKS.get(a)
        if fn is not None:
            s = fn(s)
    return s

# -----------------------------
# API call + latency measurement
# -----------------------------
def latency_summary(lat_ms: np.ndarray, batch_size: int):
    lat_ms = np.array(lat_ms, dtype=np.float64)
    if len(lat_ms) == 0:
        return None
    mean = float(lat_ms.mean())
    return {
        "n_requests": int(len(lat_ms)),
        "batch_size": int(batch_size),
        "mean_ms": mean,
        "median_ms": float(np.median(lat_ms)),
        "p90_ms": float(np.percentile(lat_ms, 90)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "p99_ms": float(np.percentile(lat_ms, 99)),
        "min_ms": float(lat_ms.min()),
        "max_ms": float(lat_ms.max()),
        "throughput_requests_per_s": float(1000.0 / mean),
        "throughput_texts_per_s": float(batch_size * (1000.0 / mean)),
    }

def post_predict(url, texts, batch_size=128, timeout=120, warmup_batches=2):
    # warmup (non mesuré)
    warm = min(len(texts), warmup_batches * batch_size)
    if warm > 0:
        for i in range(0, warm, batch_size):
            batch = texts[i:i+batch_size]
            r = requests.post(url, json={"texts": batch}, timeout=timeout)
            r.raise_for_status()

    probs = []
    lat_ms = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]

        t0 = time.perf_counter()
        r = requests.post(url, json={"texts": batch}, timeout=timeout)
        r.raise_for_status()
        dt = (time.perf_counter() - t0) * 1000.0
        lat_ms.append(dt)

        js = r.json()
        probs.extend([item["probs"] for item in js["results"]])

    yprob = np.zeros((len(probs), len(LABELS)), dtype=np.float32)
    for i, p in enumerate(probs):
        for j, l in enumerate(LABELS):
            yprob[i, j] = float(p[l])

    return yprob, np.array(lat_ms, dtype=np.float64)

# -----------------------------
# Metrics
# -----------------------------
def auc_macro(y_true, y_prob):
    vals = []
    per = {}
    for j, l in enumerate(LABELS):
        yt = y_true[:, j]
        if len(np.unique(yt)) < 2:
            per[l] = None
            continue
        v = roc_auc_score(yt, y_prob[:, j])
        per[l] = float(v)
        vals.append(v)
    return (float(np.mean(vals)) if vals else None), per

# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000", help="Base URL of API")
    ap.add_argument("--sample_csv", required=True, help="CSV sample (id, comment_text)")
    ap.add_argument("--labels_csv", default="", help="CSV labels (id + 6 labels)")
    ap.add_argument("--mode", choices=["raw", "hardened"], default="raw")
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--attacks", default="leet,separators,zero_width", help="Comma list")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--warmup_batches", type=int, default=2)
    ap.add_argument("--out", default="audit_2k_results.json")
    args = ap.parse_args()

    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]

    df = pd.read_csv(args.sample_csv, encoding="utf-8")
    if "comment_text" not in df.columns:
        raise ValueError(f"comment_text absent. Colonnes: {list(df.columns)}")
    df["comment_text"] = df["comment_text"].fillna("").astype(str)

    has_labels = bool(args.labels_csv)
    y_true = None

    if has_labels:
        lab = pd.read_csv(args.labels_csv, encoding="utf-8")
        if "id" in df.columns and "id" in lab.columns:
            dfm = df.merge(lab, on="id", how="inner")
        else:
            dfm = df.copy()
            for c in LABELS:
                dfm[c] = lab[c].values[:len(dfm)]

        # remove non-annotated if present (toxic == -1)
        if "toxic" in dfm.columns:
            dfm = dfm[dfm["toxic"] != -1].reset_index(drop=True)

        for c in LABELS:
            dfm[c] = dfm[c].fillna(0).astype(int).clip(0, 1)

        y_true = dfm[LABELS].values.astype(int)
        texts_clean = dfm["comment_text"].tolist()
    else:
        texts_clean = df["comment_text"].tolist()

    texts_adv = [apply_attacks(t, attacks) for t in texts_clean]

    endpoint = "/predict_hardened" if args.mode == "hardened" else "/predict"
    url = args.api.rstrip("/") + endpoint

    # --- API predictions + latency ---
    yprob_clean, lat_clean = post_predict(
        url, texts_clean, batch_size=args.batch_size, timeout=args.timeout, warmup_batches=args.warmup_batches
    )
    yprob_adv, lat_adv = post_predict(
        url, texts_adv, batch_size=args.batch_size, timeout=args.timeout, warmup_batches=args.warmup_batches
    )

    ypred_clean = (yprob_clean >= args.threshold).astype(int)
    ypred_adv = (yprob_adv >= args.threshold).astype(int)

    # --- robustness without labels: probability drop on toxic ---
    focus = "toxic"
    j_focus = LABELS.index(focus)
    drop = (yprob_clean[:, j_focus] - yprob_adv[:, j_focus]).astype(np.float64)

    res = {
        "mode": args.mode,
        "endpoint": endpoint,
        "api": args.api,
        "threshold": args.threshold,
        "attacks": attacks,
        "n": int(len(texts_clean)),
        "focus_label": focus,
        "drop_mean": float(drop.mean()),
        "drop_median": float(np.median(drop)),
        "drop_p90": float(np.percentile(drop, 90)),
        "asr_drop_ge_0_30": float((drop >= 0.30).mean()),
        "latency_clean": latency_summary(lat_clean, args.batch_size),
        "latency_obfuscated": latency_summary(lat_adv, args.batch_size),
    }

    if res["latency_clean"] and res["latency_obfuscated"]:
        res["latency_delta"] = {
            "mean_ms": float(res["latency_obfuscated"]["mean_ms"] - res["latency_clean"]["mean_ms"]),
            "p95_ms": float(res["latency_obfuscated"]["p95_ms"] - res["latency_clean"]["p95_ms"]),
            "p99_ms": float(res["latency_obfuscated"]["p99_ms"] - res["latency_clean"]["p99_ms"]),
        }

    # --- metrics if labels available ---
    if has_labels and y_true is not None:
        f1_micro_clean = f1_score(y_true, ypred_clean, average="micro", zero_division=0)
        f1_macro_clean = f1_score(y_true, ypred_clean, average="macro", zero_division=0)
        auc_macro_clean, auc_per_clean = auc_macro(y_true, yprob_clean)

        f1_micro_adv = f1_score(y_true, ypred_adv, average="micro", zero_division=0)
        f1_macro_adv = f1_score(y_true, ypred_adv, average="macro", zero_division=0)
        auc_macro_adv, auc_per_adv = auc_macro(y_true, yprob_adv)

        res["clean"] = {
            "f1_micro": float(f1_micro_clean),
            "f1_macro": float(f1_macro_clean),
            "auc_macro": auc_macro_clean,
            "auc_per_label": auc_per_clean,
        }
        res["obfuscated"] = {
            "f1_micro": float(f1_micro_adv),
            "f1_macro": float(f1_macro_adv),
            "auc_macro": auc_macro_adv,
            "auc_per_label": auc_per_adv,
        }
        res["delta_perf"] = {
            "f1_micro": float(f1_micro_adv - f1_micro_clean),
            "f1_macro": float(f1_macro_adv - f1_macro_clean),
            "auc_macro": (None if (auc_macro_clean is None or auc_macro_adv is None) else float(auc_macro_adv - auc_macro_clean)),
        }

        # Label-aware ASR (evasion): among toxic positives, how many become toxic=0
        idx_pos = (y_true[:, j_focus] == 1)
        res["asr_evasion_toxic_pos"] = (float((ypred_adv[idx_pos, j_focus] == 0).mean()) if idx_pos.any() else None)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()