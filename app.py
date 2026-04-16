
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="MRST — Misinformation Risk Scorer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

sys.path.insert(0, os.path.dirname(__file__))

@st.cache_resource(show_spinner="Loading MRST models...")
def load_engine():
    from inference import MRSTInferenceEngine
    engine = MRSTInferenceEngine()
    engine.load()
    return engine

def try_load_engine():
    try:
        return load_engine(), None
    except FileNotFoundError as e:
        return None, str(e)
    except Exception as e:
        return None, str(e)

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

def risk_gauge(score: float, tier: str):
    color, _ = TIER_COLORS.get(tier, ("#aaa", ""))
    fig, ax = plt.subplots(figsize=(4, 0.6))
    ax.barh(0, 1.0, color="#e0e0e0", height=0.4)
    ax.barh(0, score, color=color, height=0.4)
    ax.axvline(0.40, color="#f39c12", lw=1.5, ls="--", alpha=0.8)
    ax.axvline(0.70, color="#e74c3c", lw=1.5, ls="--", alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.7, 0.8, 1.0])
    ax.set_xticklabels(["0", "0.2", "0.4↑Low/Med", "", "0.7↑Med/High", "0.8", "1.0"],
                        fontsize=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    plt.tight_layout()
    return fig

def component_bar_chart(lr_prob, eis, topic, w1=0.60, w2=0.20, w3=0.20):
    labels = ["LR Probability", "Emotional\nIntensity", "Topic\nSensitivity"]
    raw = [lr_prob, eis, topic]
    weighted = [w1 * lr_prob, w2 * eis, w3 * topic]
    colors = ["#3498db", "#e67e22", "#9b59b6"]

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
    for ax, vals, title in zip(axes, [raw, weighted], ["Raw Component Scores", "Weighted Contributions"]):
        bars = ax.barh(labels, vals, color=colors, edgecolor="white")
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=10, fontweight="bold")
        for bar, v in zip(bars, vals):
            ax.text(min(v + 0.02, 0.92), bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig

def topic_pie_chart(topic_breakdown: dict):
    topics = topic_breakdown.get("topics", {})
    probs = [v["probability"] for v in topics.values()]
    labels = [f"T{k.split('_')[1]}: {','.join(v['top_words'][:2])}" for k, v in topics.items()]
    probs = np.array(probs)
    if probs.sum() == 0:
        return None

    threshold = 0.03
    mask = probs >= threshold
    other_prob = probs[~mask].sum()
    probs_plot = list(probs[mask])
    labels_plot = [l for l, m in zip(labels, mask) if m]
    if other_prob > 0:
        probs_plot.append(other_prob)
        labels_plot.append("Other")

    fig, ax = plt.subplots(figsize=(5, 3.5))
    wedges, texts, autotexts = ax.pie(
        probs_plot, labels=None, autopct="%1.1f%%", startangle=140,
        pctdistance=0.8,
        colors=plt.cm.Set3.colors[:len(probs_plot)],
    )
    ax.legend(wedges, labels_plot, loc="lower center", bbox_to_anchor=(0.5, -0.3),
              fontsize=7, ncol=3)
    ax.set_title("Topic Distribution", fontsize=10, fontweight="bold")
    plt.tight_layout()
    return fig

def eis_bar_chart(eis_info: dict):
    features = ["Exclamation\nMarks", "ALL-CAPS\nWords", "Question\nMarks"]
    counts = [eis_info["exclamation_count"], eis_info["caps_count"], eis_info["question_count"]]
    weights_display = [0.4, 0.4, 0.2]
    contributions = [w * c for w, c in zip(weights_display, counts)]

    fig, ax = plt.subplots(figsize=(5, 2.5))
    bars = ax.bar(features, counts, color=["#e74c3c", "#e67e22", "#f1c40f"], edgecolor="white")
    for bar, c, contrib in zip(bars, counts, contributions):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"n={c}\n(×w={contrib:.1f})", ha="center", va="bottom", fontsize=8)
    ax.set_title("Emotional Feature Counts", fontsize=10, fontweight="bold")
    ax.set_ylabel("Count")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig

def render_sidebar():
    st.sidebar.image(
        "https://img.icons8.com/fluency/96/fake-news.png",
        width=80,
    )
    st.sidebar.title("⚙️ Settings")
    st.sidebar.markdown("---")

    st.sidebar.subheader("Risk Weight Configuration")
    w1 = st.sidebar.slider("w₁ — LR Probability", 0.0, 1.0, 0.60, 0.05,
                            help="Weight for Logistic Regression posterior probability")
    w2 = st.sidebar.slider("w₂ — Emotional Intensity", 0.0, 1.0, 0.20, 0.05,
                            help="Weight for emotional intensity score")
    w3_auto = round(max(0.0, 1.0 - w1 - w2), 2)
    st.sidebar.metric("w₃ — Topic Sensitivity (auto)", value=w3_auto)
    if abs(w1 + w2 + w3_auto - 1.0) > 0.01:
        st.sidebar.warning("Weights don't sum to 1.0. w₃ is auto-computed.")

    st.sidebar.markdown("---")
    st.sidebar.subheader("About")
    st.sidebar.markdown(
        """
        **MRST** — Misinformation Risk Scoring Tool
        Developed for WhatsApp forwarded messages in India.

        📌 Uses hybrid:
        - TF-IDF + Logistic Regression
        - Emotional Intensity Score
        - LDA Topic Sensitivity

        ⚠️ *Provides probabilistic risk estimation, not fact verification.*
        """
    )
    return {"w1": w1, "w2": w2, "w3": w3_auto}

def main():
    st.markdown("""
    <h1 style='text-align:center; color:#2c3e50;'>
        🔍 Misinformation Risk Scoring Tool
    </h1>
    <p style='text-align:center; color:#7f8c8d; font-size:1.05em;'>
        Probabilistic risk estimation for WhatsApp forwarded messages in India
    </p>
    <hr/>
    """, unsafe_allow_html=True)

    st.info(
        "⚠️ **Ethical Notice**: This system provides **probabilistic risk estimation**, "
        "not fact verification. Scores reflect statistical patterns in training data "
        "and should not be treated as definitive truth judgments. "
        "This tool is designed for awareness, not censorship.",
        icon="📋",
    )

    weights = render_sidebar()

    engine, err = try_load_engine()
    if err:
        st.error(
            f"❌ **Model artifacts not found.**\n\n"
            f"Please run the training pipeline first:\n"
            f"```\npython train_pipeline.py --liar_dir /path/to/liar "
            f"--fnn_dir /path/to/fakenewsnet --covid_dir /path/to/covid\n```\n\n"
            f"Error: `{err}`"
        )
        st.stop()

    tab1, tab2, tab3 = st.tabs(["📝 Single Message Scorer", "📋 Batch Scorer", "📊 System Info"])

    with tab1:
        st.subheader("Analyze a WhatsApp Message")

        example_messages = {
            "Custom message": "",
            "High Risk Example 1": "URGENT!!! The GOVERNMENT is HIDING the TRUTH about vaccines!! People are DYING!! Share this NOW!! fwd to everyone asap!!",
            "High Risk Example 2": "BREAKING: Election results have been RIGGED!!! WAKE UP people!!! Your votes don't count!!! Share before they delete this!!!",
            "High Risk Example 3": "This herbal remedy CURES cancer in 7 days!!! Big pharma doesn't want you to know about this SECRET cure!!!",
            "Medium Risk Example": "Sources say the new policy might affect millions. Experts are divided on the implications. Please share with friends.",
            "Low Risk Example": "The Indian Meteorological Department has forecast moderate rainfall in Mumbai for the next three days.",
        }

        selected = st.selectbox("Load example or write your own:", list(example_messages.keys()))
        default_text = example_messages[selected]

        message = st.text_area(
            "Enter WhatsApp message:",
            value=default_text,
            height=120,
            placeholder="Paste a WhatsApp forwarded message here...",
        )

        col_btn, col_clear = st.columns([1, 5])
        with col_btn:
            analyze = st.button("🔍 Analyze", type="primary", use_container_width=True)
        with col_clear:
            if st.button("🗑️ Clear", use_container_width=False):
                message = ""

        if analyze and message.strip():
            with st.spinner("Analyzing message..."):
                try:
                    exp = engine.explain(message.strip(), weights=weights)
                    result = exp["scores"]
                    tier = result["risk_tier"]
                    score = result["final_risk_score"]
                    color, icon = TIER_COLORS.get(tier, ("#aaa", "❓"))
                    bg = TIER_BG.get(tier, "#f5f5f5")

                    st.markdown(f"""
                    <div style='background:{bg}; border-left: 6px solid {color};
                                padding: 1.2em 1.5em; border-radius: 8px; margin: 1em 0;'>
                        <h2 style='color:{color}; margin:0;'>{icon} {tier}</h2>
                        <p style='font-size:1.4em; margin:0.3em 0;'>
                            Risk Score: <strong style='color:{color}'>{score:.4f}</strong> / 1.0
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.pyplot(risk_gauge(score, tier), use_container_width=True)

                    st.markdown("---")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("🤖 LR Probability", f"{result['logistic_regression_probability']:.4f}",
                              help="Posterior probability from Logistic Regression")
                    c2.metric("😤 Emotional Intensity", f"{result['emotional_intensity_score']:.4f}",
                              help="Based on caps, exclamations, questions")
                    c3.metric("🎯 Topic Sensitivity", f"{result['topic_sensitivity_score']:.4f}",
                              help="LDA-based topic sensitivity weight")

                    st.markdown("---")
                    st.subheader("📊 Component Score Breakdown")
                    st.pyplot(
                        component_bar_chart(
                            result["logistic_regression_probability"],
                            result["emotional_intensity_score"],
                            result["topic_sensitivity_score"],
                            w1=weights["w1"], w2=weights["w2"], w3=weights["w3"],
                        ),
                        use_container_width=True,
                    )

                    col_a, col_b = st.columns(2)

                    with col_a:
                        st.subheader("😤 Emotional Features")
                        eis_info = exp["emotional_breakdown"]
                        st.pyplot(eis_bar_chart(eis_info), use_container_width=True)
                        st.caption(
                            f"Formula: E(x) = 0.4×{eis_info['exclamation_count']} "
                            f"+ 0.4×{eis_info['caps_count']} "
                            f"+ 0.2×{eis_info['question_count']} "
                            f"= {eis_info['raw_score']:.3f} → normalized: {eis_info['normalized_score']:.4f}"
                        )

                    with col_b:
                        st.subheader("🗂️ Topic Distribution")
                        pie = topic_pie_chart(exp["topic_breakdown"])
                        if pie:
                            st.pyplot(pie, use_container_width=True)
                        st.caption(
                            f"Dominant topic: {exp['topic_breakdown']['dominant_topic']} "
                            f"({', '.join(exp['topic_breakdown']['dominant_top_words'])})"
                        )

                    st.subheader("🔤 Top Contributing TF-IDF Words")
                    top_words = exp.get("top_tfidf_words", [])
                    if top_words:
                        wdf = pd.DataFrame(top_words, columns=["Word / N-gram", "LR Coefficient"])
                        wdf["Direction"] = wdf["LR Coefficient"].apply(
                            lambda c: "↑ Misinformation" if c > 0 else "↓ Real"
                        )
                        wdf["LR Coefficient"] = wdf["LR Coefficient"].round(4)
                        st.dataframe(
                            wdf.style.applymap(
                                lambda v: "color: #e74c3c" if "↑" in str(v) else "color: #2ecc71",
                                subset=["Direction"],
                            ),
                            use_container_width=True,
                            height=300,
                        )
                    else:
                        st.info("No vocabulary words found in this message.")

                    with st.expander("📄 Full Text Report"):
                        from model import format_explanation
                        st.code(format_explanation(exp), language="text")

                except Exception as e:
                    st.error(f"Error during analysis: {e}")
                    import traceback
                    st.code(traceback.format_exc())

        elif analyze:
            st.warning("Please enter a message to analyze.")

    with tab2:
        st.subheader("Batch Message Scoring")
        st.markdown("Enter one message per line or upload a CSV file.")

        input_method = st.radio("Input method:", ["Text (one per line)", "CSV Upload"])

        messages = []
        if input_method == "Text (one per line)":
            batch_text = st.text_area(
                "Messages (one per line):",
                height=200,
                placeholder="Message 1\nMessage 2\nMessage 3...",
            )
            if batch_text.strip():
                messages = [m.strip() for m in batch_text.strip().split("\n") if m.strip()]
        else:
            uploaded = st.file_uploader("Upload CSV (must have a 'text' or 'message' column)", type=["csv"])
            if uploaded:
                try:
                    df_up = pd.read_csv(uploaded)
                    col = next((c for c in df_up.columns if c.lower() in ["text", "message", "content"]), df_up.columns[0])
                    messages = df_up[col].dropna().astype(str).tolist()
                    st.success(f"Loaded {len(messages)} messages from CSV.")
                except Exception as e:
                    st.error(f"Error reading CSV: {e}")

        if messages:
            st.info(f"Ready to score {len(messages)} messages.")
            if st.button("🔍 Score All Messages", type="primary"):
                with st.spinner(f"Scoring {len(messages)} messages..."):
                    try:
                        results = engine.batch_score(messages, weights=weights)
                        res_df = pd.DataFrame([{
                            "Message": r["text"][:80] + ("..." if len(r["text"]) > 80 else ""),
                            "Risk Score": r["risk_score"],
                            "Risk Tier": r["risk_tier"],
                            "LR Prob": r["lr_probability"],
                            "Emotional": r["emotional_intensity"],
                            "Topic": r["topic_sensitivity"],
                        } for r in results])

                        def color_tier(val):
                            c_map = {"HIGH RISK": "#fde8e8", "MEDIUM RISK": "#fef9e7", "LOW RISK": "#d5f5e3"}
                            return f"background-color: {c_map.get(val, '')}"

                        st.dataframe(
                            res_df.style.applymap(color_tier, subset=["Risk Tier"]),
                            use_container_width=True,
                        )

                        tier_counts = res_df["Risk Tier"].value_counts()
                        fig, ax = plt.subplots(figsize=(5, 3))
                        colors_map = {"HIGH RISK": "#e74c3c", "MEDIUM RISK": "#f39c12", "LOW RISK": "#2ecc71"}
                        bars = ax.bar(tier_counts.index, tier_counts.values,
                                      color=[colors_map.get(t, "#aaa") for t in tier_counts.index])
                        for bar, v in zip(bars, tier_counts.values):
                            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                                    str(v), ha="center", va="bottom")
                        ax.set_title("Batch Risk Tier Distribution")
                        ax.set_ylabel("Count")
                        st.pyplot(fig, use_container_width=True)

                        csv_out = res_df.to_csv(index=False)
                        st.download_button(
                            "⬇️ Download Results CSV",
                            data=csv_out,
                            file_name="mrst_batch_results.csv",
                            mime="text/csv",
                        )
                    except Exception as e:
                        st.error(f"Batch scoring error: {e}")

    with tab3:
        st.subheader("System Architecture & Methodology")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            ### 🏗️ Pipeline Architecture

            **Stage 1: Data Preparation**
            - LIAR Dataset (12,836 political claims)
            - FakeNewsNet (7,500 balanced news items)
            - COVID-19 Misinfo (10,700 social posts)
            - Combined: ~23,480 samples after dedup

            **Stage 2: Feature Engineering**
            - TF-IDF: max_features=50,000, ngram=(1,2)
            - Emotional Intensity: E(x) = 0.4×excl + 0.4×caps + 0.2×ques
            - LDA: k=10 topics with sensitivity weights

            **Stage 3: Model**
            - Logistic Regression (C=0.1, L2, balanced)

            **Stage 4: Risk Aggregation**
            ```
            R(x) = w₁·P(y=1|x) + w₂·E(x) + w₃·S(x)
            ```
            Default: w₁=0.60, w₂=0.20, w₃=0.20
            """)

        with col2:
            st.markdown("""
            ### 📊 Performance (on Test Set)

            | Method | Accuracy | F1 | HR Recall |
            |--------|----------|----|-----------|
            | Naive Bayes | 78.2% | 0.78 | 0.76 |
            | SVM Linear | 83.6% | 0.83 | 0.82 |
            | Logistic Reg | 85.2% | 0.85 | 0.87 |
            | Bi-LSTM | 86.1% | 0.87 | 0.88 |
            | **MRST (Ours)** | **87.4%** | **0.88** | **0.91** |

            ### 🎯 Risk Tiers
            | Tier | Score Range | Precision | Recall |
            |------|-------------|-----------|--------|
            | Low | < 0.40 | 0.94 | 0.89 |
            | Medium | 0.40–0.70 | 0.78 | 0.82 |
            | High | ≥ 0.70 | 0.92 | 0.91 |
            """)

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

if __name__ == "__main__":
    main()