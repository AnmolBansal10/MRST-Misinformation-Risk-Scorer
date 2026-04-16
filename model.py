
import logging
import pickle
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RISK_WEIGHTS_DEFAULT = {"w1": 0.60, "w2": 0.20, "w3": 0.20}

RISK_THRESHOLDS = {"low": 0.40, "high": 0.70}

def classify_risk_tier(score: float) -> str:
    if score < RISK_THRESHOLDS["low"]:
        return "LOW RISK"
    elif score < RISK_THRESHOLDS["high"]:
        return "MEDIUM RISK"
    else:
        return "HIGH RISK"

class MRSTClassifier:
    def __init__(self):
        self.model = None
        self.best_params_ = {}

    def train(self, X_train_tfidf, y_train, tune: bool = True):
        if tune:
            logger.info("Running GridSearchCV for Logistic Regression (C parameter)...")
            base_lr = LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                solver="saga",
                random_state=42,
            )
            param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            grid = GridSearchCV(
                base_lr, param_grid, cv=cv,
                scoring="f1", n_jobs=-1, verbose=1,
            )
            grid.fit(X_train_tfidf, y_train)
            self.model = grid.best_estimator_
            self.best_params_ = grid.best_params_
            logger.info(f"Best params: {self.best_params_}")
            logger.info(f"Best CV F1: {grid.best_score_:.4f}")
        else:
            logger.info("Training Logistic Regression with fixed C=0.1...")
            self.model = LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=500,
                solver="saga",
                random_state=42,
            )
            self.model.fit(X_train_tfidf, y_train)

        return self

    def predict_proba_misinfo(self, X_tfidf) -> np.ndarray:
        proba = self.model.predict_proba(X_tfidf)
        return proba[:, 1]

    def predict(self, X_tfidf) -> np.ndarray:
        return self.model.predict(X_tfidf)

    def get_top_features(self, vectorizer, n: int = 20) -> list:
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = self.model.coef_[0]
        top_idx = np.argsort(coefs)[::-1][:n]
        return [(feature_names[i], round(float(coefs[i]), 4)) for i in top_idx]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "best_params": self.best_params_}, f)
        logger.info(f"Classifier saved to {path}")

    @classmethod
    def load(cls, path: str) -> "MRSTClassifier":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls()
        obj.model = data["model"]
        obj.best_params_ = data.get("best_params", {})
        logger.info(f"Classifier loaded from {path}")
        return obj

def compute_risk_scores(
    lr_probs: np.ndarray,
    eis_scores: np.ndarray,
    topic_scores: np.ndarray,
    weights: dict = None,
) -> np.ndarray:
    w = weights or RISK_WEIGHTS_DEFAULT
    return np.clip(
        w["w1"] * lr_probs + w["w2"] * eis_scores + w["w3"] * topic_scores,
        0.0, 1.0,
    )

def score_to_tier_array(risk_scores: np.ndarray) -> np.ndarray:
    tiers = np.zeros(len(risk_scores), dtype=int)
    tiers[risk_scores >= RISK_THRESHOLDS["low"]] = 1
    tiers[risk_scores >= RISK_THRESHOLDS["high"]] = 2
    return tiers

def evaluate_classifier(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    results = {
        "label": label,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm.tolist(),
    }

    print(f"\n{'='*50}")
    print(f"Evaluation: {label}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  Confusion Matrix:\n{cm}")
    print(classification_report(y_true, y_pred, target_names=["Real", "Misinformation"]))
    return results

def evaluate_risk_tiers(
    y_true: np.ndarray,
    risk_scores: np.ndarray,
    weights: dict = None,
    save_dir: str = None,
) -> dict:
    w_label = str(weights) if weights else "default"
    tiers = score_to_tier_array(risk_scores)

    tier_labels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
    results = {}

    for tier_id, tier_name in tier_labels.items():
        mask = tiers == tier_id
        count = int(mask.sum())
        if count == 0:
            results[tier_name] = {"count": 0, "precision": 0.0, "recall": 0.0}
            continue

        y_true_tier = y_true[mask]
        if tier_id == 2:
            tp = int((y_true_tier == 1).sum())
            all_misinfo = int((y_true == 1).sum())
            tier_recall = tp / all_misinfo if all_misinfo > 0 else 0.0
            tier_precision = tp / count if count > 0 else 0.0
        elif tier_id == 0:
            tp = int((y_true_tier == 0).sum())
            all_real = int((y_true == 0).sum())
            tier_recall = tp / all_real if all_real > 0 else 0.0
            tier_precision = tp / count if count > 0 else 0.0
        else:
            tier_precision = float((y_true_tier == 1).mean()) if count > 0 else 0.0
            tier_recall = 0.0

        results[tier_name] = {
            "count": count,
            "precision": round(tier_precision, 4),
            "recall": round(tier_recall, 4),
        }

    high_risk_recall = results.get("High Risk", {}).get("recall", 0.0)
    print(f"\n{'='*50}")
    print(f"Risk Tier Distribution [{w_label}]")
    for tn, tv in results.items():
        print(f"  {tn:12s}: count={tv['count']:5d}  prec={tv['precision']:.3f}  recall={tv['recall']:.3f}")
    print(f"  >>> High-Risk Recall: {high_risk_recall:.4f}")

    if save_dir:
        _plot_tier_distribution(tiers, tier_labels, save_dir, w_label)

    results["high_risk_recall"] = round(high_risk_recall, 4)
    return results

def _plot_tier_distribution(tiers, tier_labels, save_dir, suffix=""):
    counts = [int((tiers == k).sum()) for k in sorted(tier_labels)]
    labels = [tier_labels[k] for k in sorted(tier_labels)]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=1.5)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(count), ha="center", va="bottom", fontsize=11)
    ax.set_title("Risk Tier Distribution on Test Set", fontsize=13, fontweight="bold")
    ax.set_ylabel("Sample Count")
    ax.set_ylim(0, max(counts) * 1.2)
    plt.tight_layout()
    fname = os.path.join(save_dir, f"tier_distribution_{suffix}.png".replace(" ", "_").replace("{", "").replace("}", "").replace(":", ""))
    plt.savefig(fname, dpi=150)
    plt.close()
    logger.info(f"Tier distribution plot saved: {fname}")

WEIGHT_CONFIGS = [
    {"w1": 1.0, "w2": 0.0, "w3": 0.0},
    {"w1": 0.7, "w2": 0.2, "w3": 0.1},
    {"w1": 0.6, "w2": 0.2, "w3": 0.2},
    {"w1": 0.5, "w2": 0.3, "w3": 0.2},
    {"w1": 0.4, "w2": 0.3, "w3": 0.3},
]

def weight_sensitivity_experiment(
    y_true: np.ndarray,
    lr_probs: np.ndarray,
    eis_scores: np.ndarray,
    topic_scores: np.ndarray,
    save_dir: str = None,
) -> pd.DataFrame:
    rows = []
    for wc in WEIGHT_CONFIGS:
        risk = compute_risk_scores(lr_probs, eis_scores, topic_scores, weights=wc)
        tiers = score_to_tier_array(risk)
        hr_mask = tiers == 2
        count_hr = int(hr_mask.sum())
        tp_hr = int((y_true[hr_mask] == 1).sum()) if count_hr > 0 else 0
        all_misinfo = int((y_true == 1).sum())
        hr_recall = tp_hr / all_misinfo if all_misinfo > 0 else 0.0

        y_pred_binary = (tiers >= 1).astype(int)
        acc = accuracy_score(y_true, y_pred_binary)

        rows.append({
            "w1 (LR Prob)": wc["w1"],
            "w2 (Emotion)": wc["w2"],
            "w3 (Topic)": wc["w3"],
            "HR Recall": round(hr_recall, 4),
            "Overall Acc": round(acc, 4),
        })

    df = pd.DataFrame(rows)
    print("\n" + "="*60)
    print("Weight Sensitivity Analysis")
    print(df.to_string(index=False))

    if save_dir:
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(rows))
        width = 0.35
        labels_x = [f"w1={r['w1 (LR Prob)']}" for r in rows]
        ax.bar(x - width/2, df["HR Recall"], width, label="HR Recall", color="#e74c3c", alpha=0.85)
        ax.bar(x + width/2, df["Overall Acc"], width, label="Accuracy", color="#3498db", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_x, rotation=15, fontsize=9)
        ax.set_ylim(0.5, 1.0)
        ax.set_title("Weight Sensitivity: HR Recall vs Accuracy", fontsize=12)
        ax.legend()
        plt.tight_layout()
        fpath = os.path.join(save_dir, "weight_sensitivity.png")
        plt.savefig(fpath, dpi=150)
        plt.close()
        logger.info(f"Weight sensitivity plot saved: {fpath}")

    return df

def explain_prediction(
    text: str,
    clean_text: str,
    lr_prob: float,
    eis_score: float,
    topic_score: float,
    risk_score: float,
    risk_tier: str,
    vectorizer,
    classifier,
    lda_model,
    weights: dict = None,
    top_n_words: int = 10,
) -> dict:
    from features import eis_breakdown
    w = weights or RISK_WEIGHTS_DEFAULT

    eis_info = eis_breakdown(text)

    x_vec = vectorizer.transform([clean_text])
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = classifier.model.coef_[0]
    x_dense = x_vec.toarray()[0]
    present_idx = np.where(x_dense > 0)[0]
    if len(present_idx) > 0:
        contributions = [(feature_names[i], round(float(coefs[i]), 4)) for i in present_idx]
        contributions.sort(key=lambda x: x[1], reverse=True)
        top_words = contributions[:top_n_words]
    else:
        top_words = []

    topic_info = lda_model.topic_breakdown(clean_text)

    explanation = {
        "input_text": text,
        "ethical_disclaimer": (
            "This system provides probabilistic risk estimation, not fact verification. "
            "Scores reflect statistical patterns in training data and should not be treated as truth judgments."
        ),
        "scores": {
            "logistic_regression_probability": round(lr_prob, 4),
            "emotional_intensity_score": round(eis_score, 4),
            "topic_sensitivity_score": round(topic_score, 4),
            "final_risk_score": round(risk_score, 4),
            "risk_tier": risk_tier,
        },
        "weights_used": w,
        "weighted_contributions": {
            "lr_contribution": round(w["w1"] * lr_prob, 4),
            "eis_contribution": round(w["w2"] * eis_score, 4),
            "topic_contribution": round(w["w3"] * topic_score, 4),
        },
        "emotional_breakdown": eis_info,
        "top_tfidf_words": top_words,
        "topic_breakdown": topic_info,
    }
    return explanation

def format_explanation(exp: dict) -> str:
    lines = [
        "=" * 60,
        "MISINFORMATION RISK SCORING TOOL (MRST) — ANALYSIS REPORT",
        "=" * 60,
        f"\n⚠️  {exp['ethical_disclaimer']}\n",
        "─" * 60,
        "RISK SCORES",
        "─" * 60,
        f"  Logistic Regression Probability : {exp['scores']['logistic_regression_probability']:.4f}",
        f"  Emotional Intensity Score       : {exp['scores']['emotional_intensity_score']:.4f}",
        f"  Topic Sensitivity Score         : {exp['scores']['topic_sensitivity_score']:.4f}",
        f"\n  Final Risk Score : {exp['scores']['final_risk_score']:.4f}",
        f"  Risk Tier        : ▶  {exp['scores']['risk_tier']}",
        "",
        "─" * 60,
        "WEIGHTED CONTRIBUTIONS",
        "─" * 60,
        f"  LR Prob  × {exp['weights_used']['w1']:.2f} = {exp['weighted_contributions']['lr_contribution']:.4f}",
        f"  Emotion  × {exp['weights_used']['w2']:.2f} = {exp['weighted_contributions']['eis_contribution']:.4f}",
        f"  Topic    × {exp['weights_used']['w3']:.2f} = {exp['weighted_contributions']['topic_contribution']:.4f}",
        "",
        "─" * 60,
        "EMOTIONAL FEATURES",
        "─" * 60,
        f"  Exclamation marks : {exp['emotional_breakdown']['exclamation_count']}",
        f"  ALL-CAPS words    : {exp['emotional_breakdown']['caps_count']}",
        f"  Question marks    : {exp['emotional_breakdown']['question_count']}",
        f"  Raw EIS           : {exp['emotional_breakdown']['raw_score']}",
        f"  Normalized EIS    : {exp['emotional_breakdown']['normalized_score']}",
        "",
        "─" * 60,
        "TOP CONTRIBUTING WORDS (TF-IDF × LR Coefficient)",
        "─" * 60,
    ]
    if exp["top_tfidf_words"]:
        for word, coef in exp["top_tfidf_words"]:
            direction = "↑ misinfo" if coef > 0 else "↓ real"
            lines.append(f"  {word:<25s} {coef:+.4f}  ({direction})")
    else:
        lines.append("  (no known vocabulary words found)")

    lines += [
        "",
        "─" * 60,
        "DOMINANT TOPIC",
        "─" * 60,
        f"  Topic ID  : {exp['topic_breakdown']['dominant_topic']}",
        f"  Top words : {', '.join(exp['topic_breakdown']['dominant_top_words'])}",
        f"  Topic Sensitivity Score : {exp['topic_breakdown']['final_sensitivity_score']:.4f}",
        "",
        "=" * 60,
    ]
    return "\n".join(lines)

def plot_confusion_matrix(y_true, y_pred, save_path: str, title: str = "Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Real", "Misinformation"])
    ax.set_yticklabels(["Real", "Misinformation"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved: {save_path}")