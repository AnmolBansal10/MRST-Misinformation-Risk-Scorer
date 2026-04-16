
import re
import logging
import pickle
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim import corpora, models
from gensim.models.coherencemodel import CoherenceModel

_word_tokenize = None
try:
    import nltk
    for pkg in ["punkt", "punkt_tab"]:
        nltk.download(pkg, quiet=True)
    from nltk.tokenize import word_tokenize as _wt
    _word_tokenize = _wt
except Exception:
    pass

def word_tokenize(text: str):
    if _word_tokenize is not None:
        try:
            return _word_tokenize(text)
        except Exception:
            pass
    return re.findall(r"\b[a-zA-Z]+\b", str(text).lower())

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def build_tfidf_vectorizer(train_texts):
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
    )
    X_train = vectorizer.fit_transform(train_texts)
    logger.info(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    return vectorizer, X_train

_EXCLAIM_RE = re.compile(r"!")
_QUESTION_RE = re.compile(r"\?")
_CAPS_RE = re.compile(r"\b[A-Z]{2,}\b")

_EIS_MIN = 0.0
_EIS_MAX = 1.0

def _raw_eis(text: str) -> float:
    if not isinstance(text, str):
        return 0.0
    excl = len(_EXCLAIM_RE.findall(text))
    caps = len(_CAPS_RE.findall(text))
    ques = len(_QUESTION_RE.findall(text))
    return 0.4 * excl + 0.4 * caps + 0.2 * ques

def fit_eis_normalizer(raw_scores: np.ndarray):
    global _EIS_MIN, _EIS_MAX
    _EIS_MIN = float(np.min(raw_scores))
    _EIS_MAX = float(np.max(raw_scores))
    if _EIS_MAX == _EIS_MIN:
        _EIS_MAX = _EIS_MIN + 1.0
    logger.info(f"EIS normalizer fitted: min={_EIS_MIN:.3f}, max={_EIS_MAX:.3f}")

def emotional_intensity_score(text: str) -> float:
    raw = _raw_eis(text)
    score = (raw - _EIS_MIN) / (_EIS_MAX - _EIS_MIN)
    return float(np.clip(score, 0.0, 1.0))

def emotional_intensity_scores_batch(texts) -> np.ndarray:
    return np.array([emotional_intensity_score(t) for t in texts])

def eis_breakdown(text: str) -> dict:
    if not isinstance(text, str):
        return {"exclamation_count": 0, "caps_count": 0, "question_count": 0,
                "raw_score": 0.0, "normalized_score": 0.0}
    excl = len(_EXCLAIM_RE.findall(text))
    caps = len(_CAPS_RE.findall(text))
    ques = len(_QUESTION_RE.findall(text))
    raw = 0.4 * excl + 0.4 * caps + 0.2 * ques
    norm = float(np.clip((raw - _EIS_MIN) / (_EIS_MAX - _EIS_MIN), 0.0, 1.0))
    return {
        "exclamation_count": excl,
        "caps_count": caps,
        "question_count": ques,
        "raw_score": round(raw, 4),
        "normalized_score": round(norm, 4),
    }

DEFAULT_SENSITIVITY_WEIGHTS = {
    0: 0.85, 1: 0.80, 2: 0.75, 3: 0.70, 4: 0.65,
    5: 0.50, 6: 0.40, 7: 0.35, 8: 0.30, 9: 0.25,
}

class LDATopicModel:
    def __init__(self, n_topics: int = 10, sensitivity_weights: dict = None,
                 random_state: int = 42, passes: int = 10):
        self.n_topics = n_topics
        self.sensitivity_weights = sensitivity_weights or DEFAULT_SENSITIVITY_WEIGHTS
        self.random_state = random_state
        self.passes = passes
        self.dictionary = None
        self.lda_model = None
        self._fitted = False

    def _tokenize(self, texts):
        return [word_tokenize(str(t)) for t in texts]

    def fit(self, texts):
        logger.info(f"Training LDA with k={self.n_topics} topics...")
        tokenized = self._tokenize(texts)
        self.dictionary = corpora.Dictionary(tokenized)
        self.dictionary.filter_extremes(no_below=5, no_above=0.85)
        corpus_bow = [self.dictionary.doc2bow(doc) for doc in tokenized]
        self.lda_model = models.LdaModel(
            corpus=corpus_bow,
            id2word=self.dictionary,
            num_topics=self.n_topics,
            random_state=self.random_state,
            passes=self.passes,
            alpha="auto",
            eta="auto",
            per_word_topics=False,
        )
        self._fitted = True
        self._log_topics()
        return self

    def _log_topics(self):
        logger.info("LDA Topics (top 8 words each):")
        for i in range(self.n_topics):
            top_words = [w for w, _ in self.lda_model.show_topic(i, topn=8)]
            weight = self.sensitivity_weights.get(i, 0.5)
            logger.info(f"  Topic {i} (σ={weight:.2f}): {', '.join(top_words)}")

    def get_topic_distribution(self, text: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LDA model not fitted yet.")
        tokens = word_tokenize(str(text))
        bow = self.dictionary.doc2bow(tokens)
        topic_probs = self.lda_model.get_document_topics(bow, minimum_probability=0.0)
        dist = np.zeros(self.n_topics)
        for topic_id, prob in topic_probs:
            if topic_id < self.n_topics:
                dist[topic_id] = prob
        return dist

    def topic_sensitivity_score(self, text: str) -> float:
        dist = self.get_topic_distribution(text)
        sigma = np.array([self.sensitivity_weights.get(k, 0.5) for k in range(self.n_topics)])
        score = float(np.dot(dist, sigma))
        return float(np.clip(score, 0.0, 1.0))

    def topic_sensitivity_scores_batch(self, texts) -> np.ndarray:
        return np.array([self.topic_sensitivity_score(t) for t in texts])

    def topic_breakdown(self, text: str) -> dict:
        dist = self.get_topic_distribution(text)
        topics_info = {}
        for k in range(self.n_topics):
            top_words = [w for w, _ in self.lda_model.show_topic(k, topn=5)]
            topics_info[f"topic_{k}"] = {
                "probability": round(float(dist[k]), 4),
                "sensitivity": self.sensitivity_weights.get(k, 0.5),
                "top_words": top_words,
                "contribution": round(float(dist[k]) * self.sensitivity_weights.get(k, 0.5), 4),
            }
        dominant = int(np.argmax(dist))
        return {
            "topics": topics_info,
            "dominant_topic": dominant,
            "dominant_top_words": [w for w, _ in self.lda_model.show_topic(dominant, topn=5)],
            "final_sensitivity_score": round(self.topic_sensitivity_score(text), 4),
        }

    def coherence_score(self, texts) -> float:
        tokenized = self._tokenize(texts)
        cm = CoherenceModel(
            model=self.lda_model,
            texts=tokenized,
            dictionary=self.dictionary,
            coherence="c_v",
        )
        score = cm.get_coherence()
        logger.info(f"LDA Coherence (Cv): {score:.4f}")
        return score

    def tune_n_topics(self, texts, topic_range=(5, 10, 15, 20)) -> int:
        logger.info("Tuning LDA number of topics...")
        tokenized = self._tokenize(texts)
        dictionary = corpora.Dictionary(tokenized)
        dictionary.filter_extremes(no_below=5, no_above=0.85)
        corpus_bow = [dictionary.doc2bow(doc) for doc in tokenized]

        best_k, best_score = self.n_topics, -np.inf
        for k in topic_range:
            lda = models.LdaModel(
                corpus=corpus_bow, id2word=dictionary,
                num_topics=k, random_state=self.random_state,
                passes=5, alpha="auto", eta="auto",
            )
            cm = CoherenceModel(model=lda, texts=tokenized,
                                dictionary=dictionary, coherence="c_v")
            score = cm.get_coherence()
            logger.info(f"  k={k:2d}  coherence={score:.4f}")
            if score > best_score:
                best_score = score
                best_k = k

        logger.info(f"Best k={best_k} with coherence={best_score:.4f}")
        self.n_topics = best_k
        return best_k

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.lda_model.save(os.path.join(path, "lda_model"))
        self.dictionary.save(os.path.join(path, "lda_dict"))
        meta = {
            "n_topics": self.n_topics,
            "sensitivity_weights": self.sensitivity_weights,
            "random_state": self.random_state,
            "passes": self.passes,
        }
        with open(os.path.join(path, "lda_meta.pkl"), "wb") as f:
            pickle.dump(meta, f)
        logger.info(f"LDA model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "LDATopicModel":
        with open(os.path.join(path, "lda_meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        obj = cls(
            n_topics=meta["n_topics"],
            sensitivity_weights=meta["sensitivity_weights"],
            random_state=meta["random_state"],
            passes=meta["passes"],
        )
        obj.lda_model = models.LdaModel.load(os.path.join(path, "lda_model"))
        obj.dictionary = corpora.Dictionary.load(os.path.join(path, "lda_dict"))
        obj._fitted = True
        logger.info(f"LDA model loaded from {path}")
        return obj


def save_eis_params(path: str):
    with open(path, "wb") as f:
        pickle.dump({"eis_min": _EIS_MIN, "eis_max": _EIS_MAX}, f)


def load_eis_params(path: str):
    global _EIS_MIN, _EIS_MAX
    with open(path, "rb") as f:
        params = pickle.load(f)
    _EIS_MIN = params["eis_min"]
    _EIS_MAX = params["eis_max"]
    logger.info(f"EIS params loaded: min={_EIS_MIN}, max={_EIS_MAX}")