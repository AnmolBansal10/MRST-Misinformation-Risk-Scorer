
import os
import sys
import pickle
import logging
import argparse
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

from data_loader import (
    build_corpus, preprocess_corpus, split_corpus
)
from features import (
    build_tfidf_vectorizer,
    fit_eis_normalizer, emotional_intensity_scores_batch,
    LDATopicModel, save_eis_params, load_eis_params,
    _raw_eis,
)
from model import (
    MRSTClassifier,
    compute_risk_scores, score_to_tier_array, classify_risk_tier,
    evaluate_classifier, evaluate_risk_tiers,
    weight_sensitivity_experiment,
    explain_prediction, format_explanation,
    plot_confusion_matrix,
    RISK_WEIGHTS_DEFAULT,
)

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

TFIDF_PATH = os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(ARTIFACTS_DIR, "lr_classifier.pkl")
LDA_DIR = os.path.join(ARTIFACTS_DIR, "lda")
EIS_PARAMS_PATH = os.path.join(ARTIFACTS_DIR, "eis_params.pkl")
CORPUS_PATH = os.path.join(ARTIFACTS_DIR, "processed_corpus.pkl")

def stage_data(liar_dir: str, fnn_dir: str, covid_dir: str, force: bool = False):
    if not force and os.path.exists(CORPUS_PATH):
        logger.info("Loading cached processed corpus...")
        with open(CORPUS_PATH, "rb") as f:
            return pickle.load(f)

    logger.info("=" * 50)
    logger.info("STAGE 1: Data Preparation")
    logger.info("=" * 50)
    corpus = build_corpus(liar_dir, fnn_dir, covid_dir)
    corpus = preprocess_corpus(corpus)
    train_df, val_df, test_df = split_corpus(corpus)

    splits = {"train": train_df, "val": val_df, "test": test_df, "full": corpus}
    with open(CORPUS_PATH, "wb") as f:
        pickle.dump(splits, f)
    logger.info(f"Corpus cached to {CORPUS_PATH}")
    return splits

def stage_features(splits, tune_lda: bool = False, force: bool = False):
    train_df = splits["train"]
    X_train_texts = train_df["clean_text"].values
    y_train = train_df["label"].values

    if not force and os.path.exists(TFIDF_PATH):
        logger.info("Loading cached TF-IDF vectorizer...")
        with open(TFIDF_PATH, "rb") as f:
            vectorizer = pickle.load(f)
        X_train_tfidf = vectorizer.transform(X_train_texts)
    else:
        logger.info("=" * 50)
        logger.info("STAGE 2A: TF-IDF Feature Engineering")
        logger.info("=" * 50)
        vectorizer, X_train_tfidf = build_tfidf_vectorizer(X_train_texts)
        with open(TFIDF_PATH, "wb") as f:
            pickle.dump(vectorizer, f)
        logger.info(f"TF-IDF vectorizer saved to {TFIDF_PATH}")

    if not force and os.path.exists(EIS_PARAMS_PATH):
        logger.info("Loading cached EIS params...")
        load_eis_params(EIS_PARAMS_PATH)
    else:
        logger.info("Fitting EIS normalizer on training data...")
        raw_scores = np.array([_raw_eis(t) for t in X_train_texts])
        fit_eis_normalizer(raw_scores)
        save_eis_params(EIS_PARAMS_PATH)

    if not force and os.path.exists(os.path.join(LDA_DIR, "lda_meta.pkl")):
        logger.info("Loading cached LDA model...")
        lda_model = LDATopicModel.load(LDA_DIR)
    else:
        logger.info("=" * 50)
        logger.info("STAGE 2C: LDA Topic Model Training")
        logger.info("=" * 50)
        lda_model = LDATopicModel(n_topics=10, passes=10)
        if tune_lda:
            best_k = lda_model.tune_n_topics(X_train_texts, topic_range=[5, 10, 15, 20])
            lda_model = LDATopicModel(n_topics=best_k, passes=10)
        lda_model.fit(X_train_texts)
        lda_model.coherence_score(X_train_texts[:2000])
        lda_model.save(LDA_DIR)

    return vectorizer, X_train_tfidf, y_train, lda_model

def stage_train(X_train_tfidf, y_train, tune: bool = True, force: bool = False):
    if not force and os.path.exists(CLASSIFIER_PATH):
        logger.info("Loading cached LR classifier...")
        classifier = MRSTClassifier.load(CLASSIFIER_PATH)
    else:
        logger.info("=" * 50)
        logger.info("STAGE 3: Logistic Regression Training")
        logger.info("=" * 50)
        classifier = MRSTClassifier()
        classifier.train(X_train_tfidf, y_train, tune=tune)
        classifier.save(CLASSIFIER_PATH)
    return classifier

def stage_evaluate(splits, vectorizer, lda_model, classifier):
    logger.info("=" * 50)
    logger.info("STAGE 4+5: Risk Scoring & Evaluation")
    logger.info("=" * 50)

    for split_name in ["val", "test"]:
        df = splits[split_name]
        texts = df["clean_text"].values
        y_true = df["label"].values

        logger.info(f"\nEvaluating on {split_name.upper()} set ({len(df)} samples)...")

        X_tfidf = vectorizer.transform(texts)
        lr_probs = classifier.predict_proba_misinfo(X_tfidf)
        y_pred_lr = classifier.predict(X_tfidf)

        eis_scores = emotional_intensity_scores_batch(df["text"].fillna("").values
                                                       if "text" in df.columns
                                                       else texts)

        logger.info(f"  Computing topic sensitivity scores for {split_name}...")
        topic_scores = lda_model.topic_sensitivity_scores_batch(texts)

        risk_scores = compute_risk_scores(lr_probs, eis_scores, topic_scores)

        evaluate_classifier(y_true, y_pred_lr, label=f"LR Baseline ({split_name})")
        plot_confusion_matrix(
            y_true, y_pred_lr,
            save_path=os.path.join(PLOTS_DIR, f"cm_{split_name}_lr.png"),
            title=f"LR Confusion Matrix ({split_name})",
        )

        evaluate_risk_tiers(y_true, risk_scores, save_dir=PLOTS_DIR)

        if split_name == "test":
            logger.info("\nRunning weight sensitivity experiment...")
            weight_df = weight_sensitivity_experiment(
                y_true, lr_probs, eis_scores, topic_scores, save_dir=PLOTS_DIR
            )
            weight_df.to_csv(os.path.join(ARTIFACTS_DIR, "weight_sensitivity.csv"), index=False)

    return lr_probs, eis_scores, topic_scores, risk_scores, y_true

def demo_explanation(vectorizer, classifier, lda_model):
    from data_loader import preprocess_text

    test_messages = [
        "URGENT!!! The GOVERNMENT is HIDING the TRUTH about vaccines!! People are DYING!! Share this NOW!! fwd to everyone asap!!",
        "Scientists have published a new study in Nature about climate patterns over the last decade.",
        "BREAKING: Election results have been RIGGED!!! WAKE UP people!!! Your votes don't count!!!",
        "The local municipal corporation has announced new water supply timings for residents.",
        "This herbal remedy CURES cancer in 7 days!!! Big pharma doesn't want you to know!!!",
    ]

    print("\n" + "=" * 70)
    print("EXPLAINABILITY DEMO — SAMPLE PREDICTIONS")
    print("=" * 70)

    for msg in test_messages:
        clean = preprocess_text(msg)
        x_vec = vectorizer.transform([clean])
        lr_prob = float(classifier.predict_proba_misinfo(x_vec)[0])

        from features import emotional_intensity_score
        eis = emotional_intensity_score(msg)
        topic = lda_model.topic_sensitivity_score(clean)
        risk = float(compute_risk_scores(
            np.array([lr_prob]), np.array([eis]), np.array([topic])
        )[0])
        tier = classify_risk_tier(risk)

        exp = explain_prediction(
            text=msg,
            clean_text=clean,
            lr_prob=lr_prob,
            eis_score=eis,
            topic_score=topic,
            risk_score=risk,
            risk_tier=tier,
            vectorizer=vectorizer,
            classifier=classifier,
            lda_model=lda_model,
        )
        print(format_explanation(exp))

def run_pipeline(
    liar_dir: str,
    fnn_dir: str,
    covid_dir: str,
    tune_lr: bool = True,
    tune_lda: bool = False,
    force_reprocess: bool = False,
    force_retrain: bool = False,
    run_demo: bool = True,
):
    logger.info("Starting MRST Full Pipeline")

    splits = stage_data(liar_dir, fnn_dir, covid_dir, force=force_reprocess)

    vectorizer, X_train_tfidf, y_train, lda_model = stage_features(
        splits, tune_lda=tune_lda, force=force_reprocess
    )

    classifier = stage_train(X_train_tfidf, y_train, tune=tune_lr, force=force_retrain)

    lr_probs, eis_scores, topic_scores, risk_scores, y_true = stage_evaluate(
        splits, vectorizer, lda_model, classifier
    )

    logger.info("\nTop 20 TF-IDF misinformation-predictive words:")
    top_words = classifier.get_top_features(vectorizer, n=20)
    for word, coef in top_words:
        print(f"  {word:<30s} {coef:+.4f}")

    if run_demo:
        demo_explanation(vectorizer, classifier, lda_model)

    logger.info("\n✅ MRST Pipeline complete.")
    logger.info(f"   Artifacts → {ARTIFACTS_DIR}")
    logger.info(f"   Plots     → {PLOTS_DIR}")

    return {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "lda_model": lda_model,
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MRST Training Pipeline")
    parser.add_argument("--liar_dir",  required=True, help="Path to LIAR dataset directory")
    parser.add_argument("--fnn_dir",   required=True, help="Path to FakeNewsNet directory")
    parser.add_argument("--covid_dir", required=True, help="Path to COVID-19 misinfo directory")
    parser.add_argument("--no_tune_lr",  action="store_true", help="Skip GridSearchCV for LR")
    parser.add_argument("--tune_lda",    action="store_true", help="Tune LDA topic count")
    parser.add_argument("--force",       action="store_true", help="Force reprocess & retrain")
    parser.add_argument("--no_demo",     action="store_true", help="Skip explainability demo")
    args = parser.parse_args()

    run_pipeline(
        liar_dir=args.liar_dir,
        fnn_dir=args.fnn_dir,
        covid_dir=args.covid_dir,
        tune_lr=not args.no_tune_lr,
        tune_lda=args.tune_lda,
        force_reprocess=args.force,
        force_retrain=args.force,
        run_demo=not args.no_demo,
    )