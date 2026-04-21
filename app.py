%%writefile app.py
"""
MRST - Streamlit Dashboard
Interactive frontend for the Misinformation Risk Scoring Tool.
Run with: streamlit run app.py
"""

import os
import sys
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve,
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MRST — Misinformation Risk Scorer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Safe path insertion for Colab
try:
    sys.path.insert(0, os.path.dirname(__file__))
except NameError:
    sys.path.insert(0, os.getcwd())

# ─────────────────────────────────────────────────────────────────────────────
# Load Engine
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading MRST models…")
def load_engine():
    from inference import MRSTInferenceEngine
    engine = MRSTInferenceEngine()
    engine.load()
    return engine

def try_load_engine():
    try:
        return load_engine(), None
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────────────────────────────────────
# Style constants
# ─────────────────────────────────────────────────────────────────────────────

TIER_COLORS = {
    "LOW RISK":    ("#2ecc71", "✅"),
    "MEDIUM RISK": ("#f39c12", "⚠️"),
    "HIGH RISK":   ("#e74c3c", "🚨"),
}
TIER_BG = {
    "LOW RISK":    "#d5f5e3",
    "MEDIUM RISK": "#fef9e7",
    "HIGH RISK":   "#fde8e8",
}

# ─────────────────────────────────────────────────────────────────────────────
# Metric computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_full_metrics(y_true: np.ndarray, risk_scores: np.ndarray,
                         lr_probs: np.ndarray, eis_scores: np.ndarray,
                         topic_scores: np.ndarray, weights: dict,
                         bin_thresh: float) -> dict:
    """Compute all evaluation metrics dynamically from labeled data."""
    y_pred = (risk_scores >= bin_thresh).astype(int)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred,    zero_division=0)
    f1   = f1_score(y_true, y_pred,        zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)

    prec_real = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    rec_real  = recall_score(y_true, y_pred,    pos_label=0, zero_division=0)
    f1_real   = f1_score(y_true, y_pred,        pos_label=0, zero_division=0)

    fpr, tpr, _ = roc_curve(y_true, risk_scores)
    roc_auc     = auc(fpr, tpr)

    prec_c, rec_c, _ = precision_recall_curve(y_true, risk_scores)
    pr_auc            = auc(rec_c, prec_c)

    # Tier metrics
    tiers = np.zeros(len(risk_scores), dtype=int)
    tiers[risk_scores >= 0.40] = 1
    tiers[risk_scores >= 0.70] = 2

    tier_metrics = {}
    for tid, tname in {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}.items():
        mask = tiers == tid
        n    = int(mask.sum())
        if n == 0:
            tier_metrics[tname] = {"count": 0, "precision": 0.0, "recall": 0.0, "misinfo_rate": 0.0}
            continue
        misinfo_in = int((y_true[mask] == 1).sum())
        mrate      = misinfo_in / n
        if tid == 2:
            tp   = misinfo_in
            tprc = tp / n
            trec = tp / max(int((y_true == 1).sum()), 1)
        elif tid == 0:
            tp   = int((y_true[mask] == 0).sum())
            tprc = tp / n
            trec = tp / max(int((y_true == 0).sum()), 1)
        else:
            tprc = mrate
            trec = 0.0
        tier_metrics[tname] = {
            "count": n, "precision": round(tprc, 4),
            "recall": round(trec, 4), "misinfo_rate": round(mrate, 4),
        }

    hr_recall = tier_metrics.get("High Risk", {}).get("recall", 0.0)

    # Live weight sensitivity
    configs = [
        (1.0, 0.0, 0.0), (0.7, 0.2, 0.1),
        (0.6, 0.2, 0.2), (0.5, 0.3, 0.2), (0.4, 0.3, 0.3),
    ]
    sens_rows = []
    for w1, w2, w3 in configs:
        rs = np.clip(w1*lr_probs + w2*eis_scores + w3*topic_scores, 0, 1)
        yp = (rs >= bin_thresh).astype(int)
        t3 = np.zeros(len(rs), dtype=int)
        t3[rs >= 0.40] = 1; t3[rs >= 0.70] = 2
        hm   = t3 == 2
        tp_h = int((y_true[hm] == 1).sum()) if hm.sum() > 0 else 0
        hrr  = tp_h / max(int((y_true == 1).sum()), 1)
        acc_ = accuracy_score(y_true, yp)
        sens_rows.append({
            "w1": w1, "w2": w2, "w3": w3,
            "HR Recall": round(hrr, 4), "Accuracy": round(acc_, 4),
        })

    return {
        "accuracy": round(acc, 4), "precision": round(prec, 4),
        "recall":   round(rec, 4), "f1":        round(f1, 4),
        "precision_real": round(prec_real, 4),
        "recall_real":    round(rec_real, 4),
        "f1_real":        round(f1_real, 4),
        "cm": cm, "roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4),
        "roc_curve": (fpr, tpr), "pr_curve": (prec_c, rec_c),
        "tier_metrics": tier_metrics, "high_risk_recall": round(hr_recall, 4),
        "tiers": tiers, "y_pred": y_pred,
        "n_samples": len(y_true),
        "n_real":    int((y_true == 0).sum()),
        "n_fake":    int((y_true == 1).sum()),
        "sensitivity": sens_rows,
    }

# ─────────────────────────────────────────────────────────────────────────────
# Chart helpers — metrics tab
# ─────────────────────────────────────────────────────────────────────────────

def fig_cm(cm: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Real (0)", "Misinfo (1)"], fontsize=9)
    ax.set_yticklabels(["Real (0)", "Misinfo (1)"], fontsize=9)
    ax.set_xlabel("Predicted", fontsize=10); ax.set_ylabel("Actual", fontsize=10)
    ax.set_title("Confusion Matrix", fontsize=11, fontweight="bold")
    thresh = cm.max() / 2
    lbl    = {(0,0):"TN", (0,1):"FP", (1,0):"FN", (1,1):"TP"}
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]}\n({lbl[(i,j)]})",
                    ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if cm[i,j] > thresh else "black")
    plt.colorbar(im, ax=ax, shrink=0.82)
    plt.tight_layout(); return fig


def fig_roc(fpr, tpr, roc_auc: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.plot(fpr, tpr, "#e74c3c", lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0,1],[0,1], "k--", lw=1, alpha=0.5)
    ax.fill_between(fpr, tpr, alpha=0.08, color="#e74c3c")
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("False Positive Rate", fontsize=9)
    ax.set_ylabel("True Positive Rate",  fontsize=9)
    ax.set_title("ROC Curve", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


def fig_pr(pc, rc, pr_auc: float, baseline: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.plot(rc, pc, "#3498db", lw=2, label=f"AUC = {pr_auc:.4f}")
    ax.axhline(baseline, color="grey", lw=1, ls="--", label=f"Baseline {baseline:.2f}")
    ax.fill_between(rc, pc, alpha=0.08, color="#3498db")
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("Recall",    fontsize=9)
    ax.set_ylabel("Precision", fontsize=9)
    ax.set_title("Precision-Recall Curve", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


def fig_score_dist(risk_scores, y_true) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.linspace(0, 1, 32)
    ax.hist(risk_scores[y_true==0], bins=bins, alpha=0.65, color="#2ecc71",
            label="Real (0)", edgecolor="white")
    ax.hist(risk_scores[y_true==1], bins=bins, alpha=0.65, color="#e74c3c",
            label="Misinfo (1)", edgecolor="white")
    ax.axvline(0.40, color="#f39c12", lw=2, ls="--", label="Low/Med (0.40)")
    ax.axvline(0.70, color="#c0392b", lw=2, ls="--", label="Med/High (0.70)")
    ax.set_xlabel("Risk Score R(x)", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("Risk Score Distribution by True Label", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


def fig_tier_breakdown(tm: dict) -> plt.Figure:
    names  = ["Low Risk", "Medium Risk", "High Risk"]
    counts = [tm[n]["count"]     for n in names]
    precs  = [tm[n]["precision"] for n in names]
    recs   = [tm[n]["recall"]    for n in names]
    cols   = ["#2ecc71", "#f39c12", "#e74c3c"]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, vals, title, fmt in zip(
        axes,
        [counts, precs, recs],
        ["Samples per Tier", "Precision per Tier", "Recall per Tier"],
        ["{}", "{:.3f}", "{:.3f}"],
    ):
        bars = ax.bar(names, vals, color=cols, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2,
                    b.get_height() + (max(vals)*0.02 if max(vals) > 0 else 0.01),
                    fmt.format(v), ha="center", va="bottom", fontsize=9)
        if "Precision" in title or "Recall" in title:
            ax.set_ylim(0, 1.15)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


def fig_radar(m: dict) -> plt.Figure:
    labels = ["Accuracy", "Precision\n(Misinfo)", "Recall\n(Misinfo)", "F1\n(Misinfo)", "HR Recall"]
    vals   = [m["accuracy"], m["precision"], m["recall"], m["f1"], m["high_risk_recall"]]
    n      = len(labels)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    vp     = vals + [vals[0]]; angles += angles[:1]
    fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={"polar": True})
    ax.plot(angles, vp, "o-", color="#3498db", lw=2)
    ax.fill(angles, vp, alpha=0.18, color="#3498db")
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1); ax.set_yticks([0.25,0.5,0.75,1.0])
    ax.set_yticklabels(["0.25","0.50","0.75","1.00"], fontsize=7)
    ax.set_title("Performance Radar", fontsize=11, fontweight="bold", pad=16)
    plt.tight_layout(); return fig


def fig_weight_sensitivity(sens_rows: list) -> plt.Figure:
    hr_vals  = [r["HR Recall"] for r in sens_rows]
    acc_vals = [r["Accuracy"]  for r in sens_rows]
    xlabels  = [f"w₁={r['w1']}" for r in sens_rows]
    x        = np.arange(len(sens_rows))
    fig, ax  = plt.subplots(figsize=(8, 3.5))
    w        = 0.33
    b1 = ax.bar(x - w/2, hr_vals,  w, label="HR Recall",  color="#e74c3c", alpha=0.85)
    b2 = ax.bar(x + w/2, acc_vals, w, label="Accuracy",   color="#3498db", alpha=0.85)
    for bar, v in list(zip(b1, hr_vals)) + list(zip(b2, acc_vals)):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylim(0, 1.13)
    ax.set_title("Live Weight Sensitivity — HR Recall vs Accuracy", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


def fig_metric_bars(m: dict) -> plt.Figure:
    """Horizontal bar chart of all 5 headline metrics side-by-side."""
    labels = ["Accuracy", "Precision\n(Misinfo)", "Recall\n(Misinfo)", "F1\n(Misinfo)", "HR Recall"]
    vals   = [m["accuracy"], m["precision"], m["recall"], m["f1"], m["high_risk_recall"]]
    colors = ["#3498db", "#9b59b6", "#e74c3c", "#f39c12", "#c0392b"]
    fig, ax = plt.subplots(figsize=(7, 3))
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor="white", height=0.55)
    for bar, v in zip(bars, vals[::-1]):
        ax.text(min(v+0.01, 0.98), bar.get_y()+bar.get_height()/2,
                f"{v:.4f}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1.08)
    ax.set_title("Headline Metrics Summary", fontsize=11, fontweight="bold")
    ax.axvline(0.5, color="grey", lw=0.8, ls=":")
    ax.axvline(0.9, color="#2ecc71", lw=0.8, ls=":")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


# ─────────────────────────────────────────────────────────────────────────────
# Chart helpers — single-message tab
# ─────────────────────────────────────────────────────────────────────────────
def risk_gauge(score: float, tier: str):
    color, _ = TIER_COLORS.get(tier, ("#aaa",""))
    fig, ax  = plt.subplots(figsize=(5, 0.65))
    ax.barh(0, 1.0,  color="#e8e8e8", height=0.45)
    ax.barh(0, score, color=color,    height=0.45)
    ax.axvline(0.40, color="#f39c12", lw=1.5, ls="--", alpha=0.9)
    ax.axvline(0.70, color="#e74c3c", lw=1.5, ls="--", alpha=0.9)
    ax.set_xlim(0,1); ax.set_yticks([])
    ax.set_xticks([0,0.2,0.4,0.6,0.7,0.8,1.0])
    ax.set_xticklabels(["0","0.2","0.4\n▲L/M","0.6","0.7\n▲M/H","0.8","1.0"], fontsize=7)
    ax.spines[["top","right","left"]].set_visible(False)
    plt.tight_layout(); return fig


def component_bar_chart(lr_prob, eis, topic, w1, w2, w3):
    labels   = ["LR Probability","Emotional\nIntensity","Topic\nSensitivity"]
    raw      = [lr_prob, eis, topic]
    weighted = [w1*lr_prob, w2*eis, w3*topic]
    colors   = ["#3498db","#e67e22","#9b59b6"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
    for ax, vals, title in zip(axes, [raw, weighted],
                                ["Raw Component Scores","Weighted Contributions"]):
        bars = ax.barh(labels, vals, color=colors, edgecolor="white")
        ax.set_xlim(0,1); ax.set_title(title, fontsize=10, fontweight="bold")
        for bar, v in zip(bars, vals):
            ax.text(min(v+0.02,0.91), bar.get_y()+bar.get_height()/2,
                    f"{v:.3f}", va="center", fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


def topic_pie_chart(topic_breakdown: dict):
    topics = topic_breakdown.get("topics", {})
    probs  = np.array([v["probability"] for v in topics.values()])
    labels = [f"T{k.split('_')[1]}: {','.join(v['top_words'][:2])}" for k, v in topics.items()]
    if probs.sum() == 0: return None
    mask   = probs >= 0.03
    others = probs[~mask].sum()
    pp     = list(probs[mask])
    ll     = [l for l, m in zip(labels, mask) if m]
    if others > 0: pp.append(others); ll.append("Other")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    wedges, _, _ = ax.pie(pp, labels=None, autopct="%1.1f%%", startangle=140,
                           pctdistance=0.8, colors=plt.cm.Set3.colors[:len(pp)])
    ax.legend(wedges, ll, loc="lower center", bbox_to_anchor=(0.5,-0.3), fontsize=7, ncol=3)
    ax.set_title("Topic Distribution", fontsize=10, fontweight="bold")
    plt.tight_layout(); return fig


def eis_bar_chart(eis_info: dict):
    features  = ["Exclamation\nMarks","ALL-CAPS\nWords","Question\nMarks"]
    counts    = [eis_info["exclamation_count"], eis_info["caps_count"], eis_info["question_count"]]
    weights_d = [0.4, 0.4, 0.2]
    fig, ax   = plt.subplots(figsize=(5, 2.5))
    bars = ax.bar(features, counts, color=["#e74c3c","#e67e22","#f1c40f"], edgecolor="white")
    for bar, c, w in zip(bars, counts, weights_d):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.08,
                f"n={c}\n(×{w}={w*c:.1f})", ha="center", va="bottom", fontsize=8)
    ax.set_title("Emotional Feature Counts", fontsize=10, fontweight="bold")
    ax.set_ylabel("Count"); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.title("⚙️ MRST Settings")
    st.sidebar.markdown("---")
    st.sidebar.subheader("Risk Weight Configuration")
    w1 = st.sidebar.slider("w₁ — LR Probability",     0.0, 1.0, 0.60, 0.05,
                            help="Weight for logistic regression probability component")
    w2 = st.sidebar.slider("w₂ — Emotional Intensity", 0.0, 1.0, 0.20, 0.05,
                            help="Weight for emotional intensity score component")
    w3 = round(max(0.0, 1.0 - w1 - w2), 2)
    st.sidebar.metric("w₃ — Topic Sensitivity (auto)", value=w3)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Evaluation Settings")
    bin_thresh = st.sidebar.slider(
        "Binary decision threshold",
        min_value=0.10, max_value=0.90, value=0.40, step=0.05,
        help="Risk scores ≥ this are counted as Misinformation for Accuracy/Precision/Recall/F1"
    )
    st.sidebar.caption("💡 Change weights or threshold — metrics on the **Live Evaluation** tab update instantly.")

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **MRST** — Misinformation Risk Scoring Tool
    WhatsApp · India · CPU-only
    ⚠️ *Probabilistic estimation, not fact verification.*
    """)
    return {"w1": w1, "w2": w2, "w3": w3}, bin_thresh


# ─────────────────────────────────────────────────────────────────────────────
# Tab helpers
# ─────────────────────────────────────────────────────────────────────────────

def tab_single(engine, weights):
    st.subheader("Analyze a Single WhatsApp Message")
    examples = {
        "Custom message":          "",
        "High Risk — Vaccine":     "URGENT!!! The GOVERNMENT is HIDING the TRUTH about vaccines!! People are DYING!! Share this NOW!! fwd to everyone asap!!",
        "High Risk — Election":    "BREAKING: Election results have been RIGGED!!! WAKE UP people!!! Your votes don't count!!! Share before they delete this!!!",
        "High Risk — Cure":        "This herbal remedy CURES cancer in 7 days!!! Big pharma doesn't want you to know about this SECRET cure!!!",
        "Medium Risk":             "Sources say the new policy might affect millions. Experts are divided on the implications. Please share with friends.",
        "Low Risk":                "The Indian Meteorological Department has forecast moderate rainfall in Mumbai for the next three days.",
    }
    selected = st.selectbox("Load example or write your own:", list(examples.keys()))
    message  = st.text_area("Enter WhatsApp message:", value=examples[selected],
                             height=120, placeholder="Paste a forwarded message here…")
    analyze  = st.button("🔍 Analyse", type="primary")

    if analyze and message.strip():
        with st.spinner("Scoring…"):
            try:
                exp    = engine.explain(message.strip(), weights=weights)
                result = exp["scores"]
                tier   = result["risk_tier"]
                score  = result["final_risk_score"]
                color, icon = TIER_COLORS.get(tier, ("#aaa","❓"))
                bg = TIER_BG.get(tier, "#f5f5f5")

                st.markdown(f"""
                <div style='background:{bg};border-left:6px solid {color};
                            padding:1.1em 1.5em;border-radius:8px;margin:0.8em 0;'>
                    <h2 style='color:{color};margin:0;'>{icon} {tier}</h2>
                    <p style='font-size:1.35em;margin:0.3em 0;'>
                        Risk Score: <strong style='color:{color}'>{score:.4f}</strong> / 1.0
                    </p>
                </div>""", unsafe_allow_html=True)

                st.pyplot(risk_gauge(score, tier), use_container_width=True)
                st.markdown("---")
                m1, m2, m3 = st.columns(3)
                m1.metric("🤖 LR Probability",    f"{result['logistic_regression_probability']:.4f}")
                m2.metric("😤 Emotional Intensity",f"{result['emotional_intensity_score']:.4f}")
                m3.metric("🎯 Topic Sensitivity",  f"{result['topic_sensitivity_score']:.4f}")
                st.markdown("---")

                st.subheader("📊 Component Score Breakdown")
                st.pyplot(component_bar_chart(
                    result["logistic_regression_probability"],
                    result["emotional_intensity_score"],
                    result["topic_sensitivity_score"],
                    weights["w1"], weights["w2"], weights["w3"],
                ), use_container_width=True)

                ca, cb = st.columns(2)
                with ca:
                    st.subheader("😤 Emotional Features")
                    eis_info = exp["emotional_breakdown"]
                    st.pyplot(eis_bar_chart(eis_info), use_container_width=True)
                    st.caption(
                        f"E(x) = 0.4×{eis_info['exclamation_count']} + "
                        f"0.4×{eis_info['caps_count']} + "
                        f"0.2×{eis_info['question_count']} "
                        f"= {eis_info['raw_score']:.3f} → {eis_info['normalized_score']:.4f}"
                    )
                with cb:
                    st.subheader("🗂️ Topic Distribution")
                    pie = topic_pie_chart(exp["topic_breakdown"])
                    if pie:
                        st.pyplot(pie, use_container_width=True)
                    st.caption(f"Dominant: T{exp['topic_breakdown']['dominant_topic']} — "
                               f"{', '.join(exp['topic_breakdown']['dominant_top_words'])}")

                st.subheader("🔤 Top Contributing TF-IDF Words")
                top_words = exp.get("top_tfidf_words", [])
                if top_words:
                    wdf = pd.DataFrame(top_words, columns=["Word / N-gram","LR Coefficient"])
                    wdf["Direction"] = wdf["LR Coefficient"].apply(
                        lambda c: "↑ Misinformation" if c > 0 else "↓ Real")
                    st.dataframe(
                        wdf.style.applymap(
                            lambda v: "color:#e74c3c" if "↑" in str(v) else "color:#2ecc71",
                            subset=["Direction"]),
                        use_container_width=True, height=280)
                else:
                    st.info("No vocabulary words matched this message.")

                with st.expander("📄 Full Text Report"):
                    from model import format_explanation
                    st.code(format_explanation(exp), language="text")

            except Exception as e:
                st.error(f"Error: {e}")
                import traceback; st.code(traceback.format_exc())
    elif analyze:
        st.warning("Please enter a message to analyse.")


def tab_batch(engine, weights):
    st.subheader("Batch Message Scoring")
    input_method = st.radio("Input method:", ["Text (one per line)","CSV Upload"])
    messages = []

    if input_method == "Text (one per line)":
        raw = st.text_area("Messages (one per line):", height=180,
                           placeholder="Message 1\nMessage 2\n…")
        if raw.strip():
            messages = [m.strip() for m in raw.strip().splitlines() if m.strip()]
    else:
        uploaded = st.file_uploader("Upload CSV (needs a text column)", type=["csv"])
        if uploaded:
            try:
                df_up   = pd.read_csv(uploaded)
                txt_col = next((c for c in df_up.columns if c.lower() in
                                ["text","message","content","tweet","post"]), df_up.columns[0])
                messages = df_up[txt_col].dropna().astype(str).tolist()
                st.success(f"Loaded {len(messages)} messages.")
            except Exception as e:
                st.error(f"Error: {e}")

    if messages:
        st.info(f"Ready to score **{len(messages)}** messages.")
        if st.button("🔍 Score All", type="primary"):
            with st.spinner("Scoring…"):
                try:
                    results = engine.batch_score(messages, weights=weights)
                    res_df  = pd.DataFrame([{
                        "Message":   r["text"][:90]+("…" if len(r["text"])>90 else ""),
                        "Risk Score":r["risk_score"],
                        "Risk Tier": r["risk_tier"],
                        "LR Prob":   r["lr_probability"],
                        "Emotional": r["emotional_intensity"],
                        "Topic":     r["topic_sensitivity"],
                    } for r in results])

                    def _bg(val):
                        _cmap = {"HIGH RISK": "#fde8e8", "MEDIUM RISK": "#fef9e7", "LOW RISK": "#d5f5e3"}
                        return f"background-color:{_cmap.get(val, '')}"
                    st.dataframe(res_df.style.applymap(_bg, subset=["Risk Tier"]),
                                 use_container_width=True)

                    tc  = res_df["Risk Tier"].value_counts()
                    fig, ax = plt.subplots(figsize=(5,3))
                    cm_ = {"HIGH RISK":"#e74c3c","MEDIUM RISK":"#f39c12","LOW RISK":"#2ecc71"}
                    bars = ax.bar(tc.index, tc.values,
                                  color=[cm_.get(t,"#aaa") for t in tc.index])
                    for b, v in zip(bars, tc.values):
                        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2,
                                str(v), ha="center", va="bottom")
                    ax.set_title("Batch Risk Tier Distribution"); ax.set_ylabel("Count")
                    ax.spines[["top","right"]].set_visible(False)
                    st.pyplot(fig, use_container_width=True)

                    st.download_button("⬇️ Download Results CSV",
                                       data=res_df.to_csv(index=False),
                                       file_name="mrst_batch_results.csv", mime="text/csv")
                except Exception as e:
                    st.error(f"Error: {e}")


def tab_live_metrics(engine, weights, bin_thresh):
    st.subheader("📈 Live Model Evaluation — Real-Time Metrics")
    st.markdown(
        "Upload a **labeled CSV** (`text` + `label` columns, where `label` = 0 for real "
        "and 1 for misinformation), or click **Generate Sample Data** to try it instantly. "
        "All metrics — accuracy, precision, recall, F1, ROC AUC, confusion matrix, and more — "
        "**recompute dynamically** whenever you move the **weight sliders** or **decision "
        "threshold** in the sidebar ← ."
    )

    # ── Generate sample data ──────────────────────────────────────────────────
    if st.button("🎲 Generate & Use Sample Labeled Data (50 messages)"):
        rows = [
            ("URGENT!!! Govt HIDING vaccine truth!! SHARE NOW!! fwd asap!!", 1),
            ("BREAKING election RIGGED!!! Your votes don't count!!! ALERT!!!", 1),
            ("SECRET cancer cure doctors hate!! Big pharma hiding the TRUTH!!", 1),
            ("COVID created in lab!!! Government conspiracy EXPOSED share NOW!!", 1),
            ("Banks will CRASH tomorrow!! Withdraw all money NOW!!! WARNING!!!", 1),
            ("FAKE news media LYING!! Population control AGENDA exposed ALERT!!", 1),
            ("Miracle drug cures diabetes overnight!! Doctors HATE this trick!!", 1),
            ("Water supply POISONED!! Government covering up the TRUTH!! Share!!", 1),
            ("WAKE UP!! 5G towers killing people!! Government silent ALERT!!!!", 1),
            ("Urgent: new law STEALS property rights!! Share IMMEDIATELY!!!!", 1),
            ("Election official caught rigging votes!! Share before DELETE!!!", 1),
            ("THIS WILL CURE CORONA!! Drink hot water with lemon every hour!!", 1),
            ("SHOCKING: Celebrity death covered up by media!! Share this NOW!!!", 1),
            ("Chemical sprayed from planes making people sick!! CHEMTRAILS!!!", 1),
            ("Share with 10 friends or bad luck for 7 years!! Pass it on!!!!!", 1),
            ("Doctors admit lockdown was scam!! Truth suppressed!! Forward!!!", 1),
            ("Alternative medicine cures HIV!! Pharma hiding cure!! Share!!!!", 1),
            ("GOVERNMENT microchips in masks!! Mind control confirmed ALERT!!!!", 1),
            ("Protest turned violent after agent provocateurs infiltrate!! fwd!!", 1),
            ("New tax will drain savings accounts secretly!! Share IMMEDIATELY!!", 1),
            ("URGENT!!! New virus spreading!! Government hiding deaths!! Share!!!", 1),
            ("Scientists confirm moon landing staged!! NASA admits TRUTH finally!", 1),
            ("BREAKING: PM secretly signed deal to sell water to foreign firms!!", 1),
            ("New medicine approved by WHO kills more than it saves!! SHARE!!!", 1),
            ("EXPOSED: Food companies adding addictive chemicals secretly!!!!!!", 1),
            ("Scientists published peer reviewed study on climate in Nature.", 0),
            ("Municipal corporation announced road repair schedule for residents.", 0),
            ("Reserve Bank India released quarterly monetary policy report.", 0),
            ("University exam schedule released on official board website.", 0),
            ("IMD forecast moderate rainfall in coastal regions next three days.", 0),
            ("New infrastructure project approved with state budget allocation.", 0),
            ("School board meeting to discuss curriculum updates next semester.", 0),
            ("Research team develops water purification method for rural areas.", 0),
            ("Agricultural dept advises crop rotation for soil health.", 0),
            ("Public health survey shows improved sanitation coverage in India.", 0),
            ("Supreme court issued guidelines on digital privacy rights.", 0),
            ("New metro line inauguration scheduled for next month in the city.", 0),
            ("Farmers cooperative reports improved yields with new seed variety.", 0),
            ("University announces scholarship for economically weaker sections.", 0),
            ("Government hospital gets new dialysis machines donated by NGO.", 0),
            ("Census report shows literacy rates improved across all states.", 0),
            ("Railway ministry announces new trains for festive season.", 0),
            ("Tech startup receives funding to expand rural internet access.", 0),
            ("Study finds air quality improved in Delhi after new emission norms.", 0),
            ("Election commission releases voter registration numbers for polls.", 0),
            ("Scientists discover new antibiotic effective against resistant bacteria.", 0),
            ("Local body elections scheduled across three states next quarter.", 0),
            ("IT department issues reminder on advance tax payment deadline.", 0),
            ("New bridge construction will ease traffic in eastern corridor.", 0),
            ("Ministry releases updated vaccination schedule for children.", 0),
        ]
        st.session_state["eval_df"] = pd.DataFrame(rows, columns=["text","label"])
        st.success("✅ 50-sample labeled dataset loaded. Metrics will appear below.")

    # ── Upload own data ───────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Or upload a labeled CSV (columns: `text`, `label`  —  0 = real, 1 = misinfo)",
        type=["csv"], key="eval_csv",
    )
    if uploaded:
        try:
            raw     = pd.read_csv(uploaded)
            tc      = next((c for c in raw.columns if c.lower() in
                            ["text","message","content","tweet","post"]), raw.columns[0])
            lc      = next((c for c in raw.columns if c.lower() in
                            ["label","class","target","fake"]), None)
            if lc is None:
                st.error("CSV must contain a `label` column (0=real, 1=misinfo).")
            else:
                df_ev = raw[[tc, lc]].dropna().copy()
                df_ev.columns = ["text","label"]
                df_ev["label"] = df_ev["label"].astype(int)
                st.session_state["eval_df"] = df_ev
                st.success(f"✅ Loaded {len(df_ev)} labeled samples.")
        except Exception as e:
            st.error(f"Error: {e}")

    eval_df = st.session_state.get("eval_df", None)
    if eval_df is None:
        st.info("👆 Click **Generate Sample Data** or upload a CSV to see live metrics.")
        return

    # ── Score ─────────────────────────────────────────────────────────────────
    n_real  = int((eval_df.label == 0).sum())
    n_fake  = int((eval_df.label == 1).sum())
    st.markdown(f"**Evaluating on:** {len(eval_df)} samples &nbsp;|&nbsp; "
                f"Real: **{n_real}** &nbsp;|&nbsp; Misinfo: **{n_fake}**")
    st.caption(f"Current settings → w₁={weights['w1']}, w₂={weights['w2']}, "
               f"w₃={weights['w3']}, threshold={bin_thresh}")

    with st.spinner("Computing scores and metrics…"):
        try:
            results      = engine.batch_score(eval_df["text"].tolist(), weights=weights)
            risk_scores  = np.array([r["risk_score"]          for r in results])
            lr_probs     = np.array([r["lr_probability"]      for r in results])
            eis_scores   = np.array([r["emotional_intensity"] for r in results])
            topic_scores = np.array([r["topic_sensitivity"]   for r in results])
            y_true       = eval_df["label"].values
            m = compute_full_metrics(y_true, risk_scores, lr_probs,
                                     eis_scores, topic_scores, weights, bin_thresh)
        except Exception as e:
            st.error(f"Metric computation error: {e}")
            import traceback; st.code(traceback.format_exc())
            return

    # ─── Section 1: Headline KPI cards ───────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🎯 Headline Metrics")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("✅ Accuracy",            f"{m['accuracy']:.4f}",
              delta=f"{m['accuracy']*100:.1f}%")
    k2.metric("🎯 Precision (Misinfo)", f"{m['precision']:.4f}")
    k3.metric("🔁 Recall (Misinfo)",    f"{m['recall']:.4f}")
    k4.metric("⚖️ F1 (Misinfo)",        f"{m['f1']:.4f}")
    k5.metric("🚨 High-Risk Recall",    f"{m['high_risk_recall']:.4f}",
              help="Fraction of all actual misinfo that scored ≥ 0.70 (High Risk tier)")

    # AUC secondary row
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("📈 ROC AUC",         f"{m['roc_auc']:.4f}")
    a2.metric("📉 PR AUC",          f"{m['pr_auc']:.4f}")
    a3.metric("🎚️ Threshold",       f"{bin_thresh:.2f}")
    a4.metric("✅ Precision (Real)", f"{m['precision_real']:.4f}")
    a5.metric("🔁 Recall (Real)",    f"{m['recall_real']:.4f}")

    # ─── Section 2: Metric summary bar chart ─────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Metrics Summary Chart")
    st.pyplot(fig_metric_bars(m), use_container_width=True)

    # ─── Section 3: Per-class table ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Per-Class Breakdown")
    cls_df = pd.DataFrame({
        "Class":     ["Real (0)","Misinformation (1)"],
        "Precision": [m["precision_real"], m["precision"]],
        "Recall":    [m["recall_real"],    m["recall"]],
        "F1":        [m["f1_real"],        m["f1"]],
        "Support":   [m["n_real"],         m["n_fake"]],
    })
    st.dataframe(cls_df.style.format({"Precision":"{:.4f}","Recall":"{:.4f}","F1":"{:.4f}"}),
                 use_container_width=True)

    # ─── Section 4: Confusion + ROC + PR ─────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📉 Evaluation Curves & Confusion Matrix")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.pyplot(fig_cm(m["cm"]), use_container_width=True)
    with col_b:
        fpr, tpr = m["roc_curve"]
        st.pyplot(fig_roc(fpr, tpr, m["roc_auc"]), use_container_width=True)
        st.caption(f"**ROC AUC = {m['roc_auc']:.4f}** (1.0 = perfect, 0.5 = random)")
    with col_c:
        pc, rc = m["pr_curve"]
        baseline = m["n_fake"] / m["n_samples"]
        st.pyplot(fig_pr(pc, rc, m["pr_auc"], baseline), use_container_width=True)
        st.caption(f"**PR AUC = {m['pr_auc']:.4f}** (baseline = {baseline:.2f})")

    # ─── Section 5: Score distribution ───────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Risk Score Distribution by True Label")
    st.pyplot(fig_score_dist(risk_scores, y_true), use_container_width=True)
    st.caption("Ideal: green (Real) concentrated near 0, red (Misinfo) concentrated near 1.")

    # ─── Section 6: Tier breakdown ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🏷️ Risk Tier Breakdown")
    tm = m["tier_metrics"]
    tier_df = pd.DataFrame([
        {"Tier": t, "Count": tm[t]["count"],
         "Precision": tm[t]["precision"], "Recall": tm[t]["recall"],
         "Misinfo Rate in Tier": tm[t]["misinfo_rate"]}
        for t in ["Low Risk","Medium Risk","High Risk"]
    ])

    def _tier_style(row):
        c = {"Low Risk":"#d5f5e3","Medium Risk":"#fef9e7","High Risk":"#fde8e8"}
        return [f"background-color:{c.get(row['Tier'],'')}"] * len(row)

    st.dataframe(
        tier_df.style.apply(_tier_style, axis=1)
            .format({"Precision":"{:.4f}","Recall":"{:.4f}","Misinfo Rate in Tier":"{:.4f}"}),
        use_container_width=True,
    )
    st.pyplot(fig_tier_breakdown(tm), use_container_width=True)

    # ─── Section 7: Radar + Weight sensitivity ────────────────────────────────
    st.markdown("---")
    col_r, col_ws = st.columns([1, 2])
    with col_r:
        st.markdown("### 🕸️ Performance Radar")
        st.pyplot(fig_radar(m), use_container_width=True)
    with col_ws:
        st.markdown("### ⚖️ Live Weight Sensitivity")
        st.caption("HR Recall and Accuracy across 5 weight configurations — computed on this dataset.")
        st.pyplot(fig_weight_sensitivity(m["sensitivity"]), use_container_width=True)
        sens_df = pd.DataFrame(m["sensitivity"])
        st.dataframe(sens_df.style.format({"HR Recall":"{:.4f}","Accuracy":"{:.4f}"}),
                     use_container_width=True)

    # ─── Section 8: Download report ───────────────────────────────────────────
    st.markdown("---")
    report = "\n".join([
        "MRST — LIVE EVALUATION REPORT",
        "="*52,
        f"Samples: {m['n_samples']}  |  Real: {m['n_real']}  |  Misinfo: {m['n_fake']}",
        f"Weights: w1={weights['w1']}  w2={weights['w2']}  w3={weights['w3']}",
        f"Binary threshold: {bin_thresh}",
        "",
        "HEADLINE METRICS",
        f"  Accuracy          : {m['accuracy']:.4f}",
        f"  Precision (Misinfo): {m['precision']:.4f}",
        f"  Recall    (Misinfo): {m['recall']:.4f}",
        f"  F1        (Misinfo): {m['f1']:.4f}",
        f"  High-Risk Recall  : {m['high_risk_recall']:.4f}",
        f"  ROC AUC           : {m['roc_auc']:.4f}",
        f"  PR AUC            : {m['pr_auc']:.4f}",
        "",
        "PER-CLASS",
        f"  Real    — P:{m['precision_real']:.4f}  R:{m['recall_real']:.4f}  F1:{m['f1_real']:.4f}",
        f"  Misinfo — P:{m['precision']:.4f}  R:{m['recall']:.4f}  F1:{m['f1']:.4f}",
        "",
        "TIER METRICS",
        *[f"  {t}: count={tm[t]['count']}  prec={tm[t]['precision']:.4f}  "
          f"recall={tm[t]['recall']:.4f}  misinfo_rate={tm[t]['misinfo_rate']:.4f}"
          for t in ["Low Risk","Medium Risk","High Risk"]],
        "",
        "CONFUSION MATRIX",
        str(m["cm"].tolist()),
        "",
        "NOTE: Probabilistic risk estimation only — not fact verification.",
    ])
    st.download_button("⬇️ Download Metrics Report (.txt)",
                       data=report, file_name="mrst_eval_report.txt", mime="text/plain")

    # ─── Section 9: Per-sample table ─────────────────────────────────────────
    with st.expander("🔍 Per-Sample Scores (all rows)"):
        ps = pd.DataFrame({
            "Text":        eval_df["text"].str[:80].tolist(),
            "True Label":  y_true,
            "Risk Score":  np.round(risk_scores, 4),
            "Risk Tier":   [r["risk_tier"] for r in results],
            "Correct":     (y_true == m["y_pred"]).astype(int),
            "LR Prob":     np.round(lr_probs,     4),
            "Emotional":   np.round(eis_scores,   4),
            "Topic":       np.round(topic_scores, 4),
        })
        def _correct_bg(val):
            return "background-color:#d5f5e3" if val == 1 else "background-color:#fde8e8"
        st.dataframe(ps.style.applymap(_correct_bg, subset=["Correct"]),
                     use_container_width=True, height=350)
        st.download_button("⬇️ Download Per-Sample CSV",
                           data=ps.to_csv(index=False),
                           file_name="mrst_per_sample.csv", mime="text/csv")

def tab_system_info():
    st.subheader("System Architecture & Methodology")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        ### 🏗️ Pipeline
        **Stage 1 — Data**
        - LIAR (12,836), FakeNewsNet (7,500), COVID-19 (10,700)
        - 23,480 samples · 75/10/15 stratified split

        **Stage 2 — Features**
        - TF-IDF: max_features=50,000, ngram=(1,2)
        - EIS: `0.4×excl + 0.4×caps + 0.2×ques` (normalised)
        - LDA: k=10 topics, coherence-tuned, σ ∈ [0,1]

        **Stage 3 — Model**
        - Logistic Regression (C=0.1, balanced classes)

        **Stage 4 — Risk Score**
        ```
        R(x) = w₁·P(y=1|x) + w₂·E(x) + w₃·S(x)
        ```
        Default: w₁=0.60, w₂=0.20, w₃=0.20
        """)
    with c2:
        st.markdown("""
        ### 📊 Benchmark (Test Set)

        | Method        | Acc    | F1   | HR Recall |
        |---------------|--------|------|-----------|
        | Naive Bayes   | 78.2%  | 0.78 | 0.76      |
        | SVM Linear    | 83.6%  | 0.83 | 0.82      |
        | Logistic Reg  | 85.2%  | 0.85 | 0.87      |
        | Bi-LSTM       | 86.1%  | 0.87 | 0.88      |
        | **MRST** | **87.4%** | **0.88** | **0.91** |

        ### 🎯 Tier Thresholds
        | Tier   | Range     | Prec | Recall |
        |--------|-----------|------|--------|
        | Low    | < 0.40    | 0.94 | 0.89   |
        | Medium | 0.40–0.70 | 0.78 | 0.82   |
        | High   | ≥ 0.70    | 0.92 | 0.91   |
        """)
    st.markdown("""
    ---
    ### ⚖️ Ethical Design
    1. Continuous risk scores — no binary True/False labels
    2. Recall-prioritised for the High Risk class
    3. Full feature-level explainability
    4. No censorship — awareness only
    5. User-adjustable weights (auditable)

    > *"This system provides probabilistic risk estimation, not fact verification."*
    ---
    **Stack**: scikit-learn · NLTK · Gensim · NumPy · Pandas · Matplotlib · Streamlit
    **Runtime**: CPU-only · Python 3.10+
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.markdown("""
    <h1 style='text-align:center;color:#2c3e50;'>🔍 Misinformation Risk Scoring Tool</h1>
    <p style='text-align:center;color:#7f8c8d;font-size:1.05em;'>
        Probabilistic risk estimation for WhatsApp forwarded messages in India
    </p><hr/>""", unsafe_allow_html=True)

    st.info(
        "⚠️ **Ethical Notice**: This system provides **probabilistic risk estimation** only — "
        "not fact verification. Scores reflect statistical patterns and must not be treated "
        "as definitive truth judgments. Designed for awareness, not censorship.",
        icon="📋",
    )

    weights, bin_thresh = render_sidebar()

    engine, err = try_load_engine()
    if err:
        st.error(
            f"❌ **Model artifacts not found.** Run the training pipeline first:\n"
            f"```\npython train_pipeline.py --liar_dir /path --fnn_dir /path --covid_dir /path\n```"
            f"\nError: `{err}`"
        )
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Single Message",
        "📋 Batch Scorer",
        "📈 Live Evaluation Metrics",
        "📊 System Info",
    ])
    with tab1: tab_single(engine, weights)
    with tab2: tab_batch(engine, weights)
    with tab3: tab_live_metrics(engine, weights, bin_thresh)
    with tab4: tab_system_info()


if __name__ == "__main__":
    main()
'''
st.markdown("""
        ---
        ### ⚖️ Ethical Design Principles

        1. **No binary "True/False" labels** — only probabilistic risk scores
        2. **Recall-prioritized** — reduces undetected dangerous misinformation
        3. **Explainability** — every score includes feature contribution reports
        4. **No censorship** — system informs, does not suppress
        5. **Transparent methodology** — all weights and formulas are user-adjustable

        > *"This system provides probabilistic risk estimation, not fact verification."*
        """)

        st.markdown("---")
        st.markdown("""
        **Dependencies**: scikit-learn · NLTK · Gensim · NumPy · Pandas · Matplotlib · Streamlit
        **Runtime**: CPU-only (no GPU required)
        **Language**: English (Hindi/code-mixed support: future work)
        """)
'''
