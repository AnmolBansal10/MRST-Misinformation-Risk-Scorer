# Inference Engine

import os
import pickle
import logging
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

from data_loader import preprocess_text
from features import (
    emotional_intensity_score, eis_breakdown,
    LDATopicModel, load_eis_params,
)
from model import (
    MRSTClassifier,
    compute_risk_scores, classify_risk_tier,
    explain_prediction, format_explanation,
    RISK_WEIGHTS_DEFAULT,
)

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
TFIDF_PATH = os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(ARTIFACTS_DIR, "lr_classifier.pkl")
LDA_DIR = os.path.join(ARTIFACTS_DIR, "lda")
EIS_PARAMS_PATH = os.path.join(ARTIFACTS_DIR, "eis_params.pkl")

class MRSTInferenceEngine:
    _instance = None

    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.lda_model = None
        self._loaded = False

    @classmethod
    def get_instance(cls) -> "MRSTInferenceEngine":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load()
        return cls._instance

    def load(self, artifacts_dir: str = None):
        adir = artifacts_dir or ARTIFACTS_DIR
        tfidf_path = os.path.join(adir, "tfidf_vectorizer.pkl")
        clf_path = os.path.join(adir, "lr_classifier.pkl")
        lda_dir = os.path.join(adir, "lda")
        eis_path = os.path.join(adir, "eis_params.pkl")

        missing = []
        for p in [tfidf_path, clf_path, eis_path, os.path.join(lda_dir, "lda_meta.pkl")]:
            if not os.path.exists(p):
                missing.append(p)

        if missing:
            raise FileNotFoundError(
                f"Trained artifacts not found: {missing}\n"
                "Please run train_pipeline.py first."
            )

        logger.info("Loading MRST artifacts...")
        with open(tfidf_path, "rb") as f:
            self.vectorizer = pickle.load(f)
        self.classifier = MRSTClassifier.load(clf_path)
        load_eis_params(eis_path)
        self.lda_model = LDATopicModel.load(lda_dir)
        self._loaded = True
        logger.info("✅ MRST inference engine ready.")

    def _check_loaded(self):
        if not self._loaded:
            raise RuntimeError("Engine not loaded. Call load() first.")

    def score(self, text: str, weights: dict = None) -> dict:
        self._check_loaded()
        w = weights or RISK_WEIGHTS_DEFAULT

        clean = preprocess_text(text)

        x_vec = self.vectorizer.transform([clean])
        lr_prob = float(self.classifier.predict_proba_misinfo(x_vec)[0])

        eis = emotional_intensity_score(text)

        topic = self.lda_model.topic_sensitivity_score(clean)

        risk = float(compute_risk_scores(
            np.array([lr_prob]),
            np.array([eis]),
            np.array([topic]),
            weights=w,
        )[0])

        tier = classify_risk_tier(risk)

        return {
            "text": text,
            "clean_text": clean,
            "lr_probability": round(lr_prob, 4),
            "emotional_intensity": round(eis, 4),
            "topic_sensitivity": round(topic, 4),
            "risk_score": round(risk, 4),
            "risk_tier": tier,
            "weights": w,
            "ethical_note": (
                "This system provides probabilistic risk estimation, not fact verification. "
                "Scores reflect statistical patterns and should not be treated as truth judgments."
            ),
        }

    def explain(self, text: str, weights: dict = None, top_n: int = 10) -> dict:
        self._check_loaded()
        result = self.score(text, weights=weights)
        exp = explain_prediction(
            text=text,
            clean_text=result["clean_text"],
            lr_prob=result["lr_probability"],
            eis_score=result["emotional_intensity"],
            topic_score=result["topic_sensitivity"],
            risk_score=result["risk_score"],
            risk_tier=result["risk_tier"],
            vectorizer=self.vectorizer,
            classifier=self.classifier,
            lda_model=self.lda_model,
            weights=weights,
            top_n_words=top_n,
        )
        return exp

    def batch_score(self, texts: list, weights: dict = None) -> list:
        return [self.score(t, weights=weights) for t in texts]

    def format_report(self, text: str, weights: dict = None) -> str:
        exp = self.explain(text, weights=weights)
        return format_explanation(exp)

if __name__ == "__main__":
    import sys
    engine = MRSTInferenceEngine()
    engine.load()

    if len(sys.argv) > 1:
        msg = " ".join(sys.argv[1:])
    else:
        msg = input("Enter WhatsApp message to score: ").strip()

    print(engine.format_report(msg))