
import os
import re
import string
import logging
import numpy as np
import pandas as pd
import re
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── NLTK with graceful fallback ───────────────────────────────────────────────
_NLTK_AVAILABLE = False
try:
    import nltk
    for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]:
        nltk.download(pkg, quiet=True)
    from nltk.corpus import stopwords as _nltk_sw
    from nltk.tokenize import word_tokenize as _nltk_tokenize
    from nltk.stem import WordNetLemmatizer as _WNL
    STOP_WORDS = set(_nltk_sw.words("english"))
    LEMMATIZER = _WNL()
    _NLTK_AVAILABLE = True
    logger.info("NLTK data loaded successfully.")
except Exception:
    logger.warning("NLTK data unavailable — using built-in fallback tokenizer/stopwords.")

# ── Fallback stopwords (comprehensive English list) ───────────────────────────
_FALLBACK_STOPS = {
    "a","about","above","after","again","against","all","am","an","and","any",
    "are","aren","as","at","be","because","been","before","being","below",
    "between","both","but","by","can","couldn","did","didn","do","does","doesn",
    "doing","don","down","during","each","few","for","from","further","get",
    "got","had","hadn","has","hasn","have","haven","having","he","her","here",
    "hers","herself","him","himself","his","how","i","if","in","into","is",
    "isn","it","its","itself","just","ll","m","ma","me","mightn","more","most",
    "mustn","my","myself","needn","no","nor","not","now","o","of","off","on",
    "once","only","or","other","our","ours","ourselves","out","over","own",
    "re","s","same","shan","she","should","shouldn","so","some","such","t",
    "than","that","the","their","theirs","them","themselves","then","there",
    "these","they","this","those","through","to","too","under","until","up",
    "us","ve","very","was","wasn","we","were","weren","what","when","where",
    "which","while","who","whom","why","will","with","won","wouldn","y","you",
    "your","yours","yourself","yourselves","also","would","could","may","might",
    "shall","need","dare","used","ought","go","going","gone","went","come",
    "came","coming","see","saw","seen","know","knew","known","think","thought",
    "said","say","says","make","made","made","take","took","taken","get","got",
    "gotten","give","gave","given","find","found","tell","told","become",
    "became","seem","seems","seemed","seem","leave","left","feel","felt","keep",
    "kept","put","set","run","ran","hold","held","turn","begin","began","show",
    "showed","shown","hear","heard","let","mean","meant","remember","start",
    "started","help","helped","talk","talked","move","moved","live","lived",
    "play","played","ask","asked","use","used","try","tried","call","called",
    "work","worked","need","needed","want","wanted","look","looked","seem",
    "really","much","many","well","still","never","always","often","usually",
    "every","each","both","few","more","most","other","some","such","no","nor",
    "only","own","same","so","than","too","very","just","but","however",
    "actually","basically","generally","recently","simply","currently","maybe",
    "probably","perhaps","definitely","certainly","clearly","obviously",
}

if not _NLTK_AVAILABLE:
    STOP_WORDS = _FALLBACK_STOPS
    # Fallback: simple regex tokenizer and no-op lemmatizer
    class _FallbackLemmatizer:
        def lemmatize(self, word, pos=None):
            # Very basic suffix stripping
            if word.endswith("ing") and len(word) > 5:
                return word[:-3]
            if word.endswith("tion") and len(word) > 6:
                return word[:-3]
            if word.endswith("ies") and len(word) > 4:
                return word[:-3] + "y"
            if word.endswith("es") and len(word) > 4:
                return word[:-2]
            if word.endswith("ed") and len(word) > 4:
                return word[:-2]
            if word.endswith("s") and len(word) > 4 and not word.endswith("ss"):
                return word[:-1]
            return word

    LEMMATIZER = _FallbackLemmatizer()

    def _nltk_tokenize(text):
        return re.findall(r"\b[a-z]+\b", text.lower())

# ── Abbreviation map ─────────────────────────────────────────────────────────
ABBREV_MAP = {
    r"\bfwd\b": "forwarded",
    r"\basap\b": "as soon as possible",
    r"\bbtw\b": "by the way",
    r"\bfyi\b": "for your information",
    r"\bimo\b": "in my opinion",
    r"\bimho\b": "in my humble opinion",
    r"\blol\b": "laughing out loud",
    r"\bomg\b": "oh my god",
    r"\bpls\b": "please",
    r"\bplz\b": "please",
    r"\bu\b": "you",
    r"\br\b": "are",
    r"\bw/\b": "with",
    r"\bw/o\b": "without",
    r"\btbh\b": "to be honest",
    r"\bsmh\b": "shaking my head",
    r"\bafaik\b": "as far as i know",
    r"\bafaict\b": "as far as i can tell",
    r"\bngl\b": "not going to lie",
    r"\bbrb\b": "be right back",
    r"\bnvm\b": "never mind",
    r"\bwtf\b": "what the fact",
    r"\bgov't\b": "government",
    r"\bgovt\b": "government",
    r"\bdr\b": "doctor",
    r"\bvs\b": "versus",
}


def preprocess_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)

    for pattern, replacement in ABBREV_MAP.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    text = re.sub(r"[^a-z\s!?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if _NLTK_AVAILABLE:
        tokens = _nltk_tokenize(text)
    else:
        tokens = re.findall(r"\b[a-z]+\b", text)
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 1]

    return " ".join(tokens)


def truncate_to_n_tokens(text: str, n: int = 50) -> str:
    """Return first n whitespace-separated tokens of text."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.split()[:n])


# ── Dataset Loaders ──────────────────────────────────────────────────────────

def load_liar(data_dir: str) -> pd.DataFrame:
    REAL_LABELS = {"true", "mostly-true", "half-true"}
    FAKE_LABELS = {"false", "mostly-false", "pants-fire"}

    liar_cols = [
        "id", "label", "statement", "subject", "speaker",
        "job_title", "state", "party", "barely_true",
        "false_count", "half_true", "mostly_true", "pants_on_fire", "context"
    ]

    dfs = []
    for split_file in ["train.tsv", "test.tsv", "valid.tsv"]:
        fpath = os.path.join(data_dir, split_file)
        if not os.path.exists(fpath):
            logger.warning(f"LIAR file not found: {fpath}")
            continue
        df = pd.read_csv(fpath, sep="\t", header=None, names=liar_cols)
        dfs.append(df)

    if not dfs:
        logger.error("No LIAR files found. Check data_dir path.")
        return pd.DataFrame(columns=["text", "label"])

    df = pd.concat(dfs, ignore_index=True)
    df["label_raw"] = df["label"].str.strip().str.lower()
    df = df[df["label_raw"].isin(REAL_LABELS | FAKE_LABELS)].copy()
    df["binary_label"] = df["label_raw"].apply(lambda x: 0 if x in REAL_LABELS else 1)
    df = df.rename(columns={"statement": "text"})[["text", "binary_label"]].copy()
    df.columns = ["text", "label"]
    logger.info(f"LIAR loaded: {len(df)} samples | real={( df.label==0).sum()} fake={(df.label==1).sum()}")
    return df


def load_fakenewsnet(data_dir: str) -> pd.DataFrame:
    fake_files = []
    real_files = []

    for root, _, files in os.walk(data_dir):
        for f in files:
            if not f.endswith(".csv"):
                continue
            fpath = os.path.join(root, f)
            flower = f.lower()
            if "fake" in flower or "gossipcop_fake" in flower or "politifact_fake" in flower:
                fake_files.append(fpath)
            elif "real" in flower or "gossipcop_real" in flower or "politifact_real" in flower:
                real_files.append(fpath)

    def _load_files(file_list, label):
        parts = []
        for fp in file_list:
            try:
                tmp = pd.read_csv(fp, low_memory=False)
                parts.append(tmp)
            except Exception as e:
                logger.warning(f"Could not read {fp}: {e}")
        if not parts:
            return pd.DataFrame()
        combined = pd.concat(parts, ignore_index=True)
        combined["label"] = label
        return combined

    fake_df = _load_files(fake_files, 1)
    real_df = _load_files(real_files, 0)

    if fake_df.empty and real_df.empty:
        logger.error("No FakeNewsNet files found.")
        return pd.DataFrame(columns=["text", "label"])

    df = pd.concat([fake_df, real_df], ignore_index=True)

    title_col = next((c for c in df.columns if "title" in c.lower()), None)
    content_col = next((c for c in df.columns if "text" in c.lower() or "content" in c.lower() or "news" in c.lower()), None)

    def build_text(row):
        parts = []
        if title_col and isinstance(row.get(title_col), str):
            parts.append(row[title_col])
        if content_col and isinstance(row.get(content_col), str):
            parts.append(truncate_to_n_tokens(row[content_col], 50))
        return " ".join(parts).strip()

    df["text"] = df.apply(build_text, axis=1)
    df = df[["text", "label"]].copy()
    df = df[df["text"].str.strip().ne("")].copy()

    # Balance: sample up to 3750 per class
    balanced_parts = []
    for lbl in [0, 1]:
        subset = df[df["label"] == lbl]
        n = min(len(subset), 3750)
        balanced_parts.append(subset.sample(n=n, random_state=42))
    df = pd.concat(balanced_parts, ignore_index=True)

    logger.info(f"FakeNewsNet loaded: {len(df)} samples | real={(df.label==0).sum()} fake={(df.label==1).sum()}")
    return df


def load_covid(data_dir: str) -> pd.DataFrame:
    csv_files = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.endswith(".csv"):
                csv_files.append(os.path.join(root, f))

    dfs = []
    for fp in csv_files:
        try:
            tmp = pd.read_csv(fp, low_memory=False)
            dfs.append(tmp)
        except Exception as e:
            logger.warning(f"Could not read {fp}: {e}")

    if not dfs:
        logger.error("No COVID dataset files found.")
        return pd.DataFrame(columns=["text", "label"])

    df = pd.concat(dfs, ignore_index=True)

    # Find text column
    text_col = next((c for c in df.columns if c.lower() in ["tweet", "text", "content", "post", "message"]), None)
    if text_col is None:
        text_col = df.select_dtypes(include="object").columns[0]

    # Find label column
    label_col = next((c for c in df.columns if c.lower() in ["label", "class", "target", "fake", "misinfo"]), None)

    if label_col is None:
        logger.error("Could not find label column in COVID dataset.")
        return pd.DataFrame(columns=["text", "label"])

    df = df[[text_col, label_col]].copy()
    df.columns = ["text", "label"]
    df = df.dropna(subset=["text", "label"])

    # Normalize label to binary
    unique_labels = df["label"].unique()
    if set(str(l).lower() for l in unique_labels) <= {"0", "1", 0, 1}:
        df["label"] = df["label"].astype(int)
    else:
        # Map string labels
        fake_kws = {"fake", "false", "misinformation", "misinfo", "rumor", "rumour", "1"}
        df["label"] = df["label"].apply(lambda x: 1 if str(x).strip().lower() in fake_kws else 0)

    logger.info(f"COVID-19 loaded: {len(df)} samples | real={(df.label==0).sum()} fake={(df.label==1).sum()}")
    return df


# ── Harmonize & Split ────────────────────────────────────────────────────────

def build_corpus(liar_dir: str, fnn_dir: str, covid_dir: str) -> pd.DataFrame:
    dfs = []
    for loader, path, name in [
        (load_liar, liar_dir, "LIAR"),
        (load_fakenewsnet, fnn_dir, "FakeNewsNet"),
        (load_covid, covid_dir, "COVID-19"),
    ]:
        df = loader(path)
        if not df.empty:
            df["source"] = name
            dfs.append(df)

    if not dfs:
        raise RuntimeError("No datasets could be loaded. Check data directories.")

    corpus = pd.concat(dfs, ignore_index=True)
    corpus = corpus.dropna(subset=["text"])
    corpus = corpus[corpus["text"].str.strip().ne("")]

    before = len(corpus)
    corpus = corpus.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logger.info(f"Removed {before - len(corpus)} duplicates. Corpus size: {len(corpus)}")
    logger.info(f"Class distribution — real: {(corpus.label==0).sum()} | fake: {(corpus.label==1).sum()}")
    return corpus


def preprocess_corpus(corpus: pd.DataFrame) -> pd.DataFrame:
    logger.info("Preprocessing corpus text...")
    corpus = corpus.copy()
    corpus["clean_text"] = corpus["text"].apply(preprocess_text)
    corpus = corpus[corpus["clean_text"].str.strip().ne("")].reset_index(drop=True)
    logger.info(f"Preprocessing complete. {len(corpus)} samples remain.")
    return corpus


def split_corpus(corpus: pd.DataFrame, random_state: int = 42):
    X = np.array(corpus["clean_text"].tolist())
    y = np.array(corpus["label"].tolist())
    idx = np.arange(len(X))

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.25, stratify=y, random_state=random_state
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.60, stratify=y_temp, random_state=random_state
    )

    X_train = X[idx_train]; X_val = X[idx_val]; X_test = X[idx_test]
    train_idx, val_idx, test_idx = idx_train, idx_val, idx_test

    if "text" in corpus.columns:
        X_raw = np.array(corpus["text"].tolist())
        has_raw = True
    else:
        has_raw = False

    X_train_raw = X_raw[train_idx] if has_raw else None
    X_val_raw   = X_raw[val_idx]   if has_raw else None
    X_test_raw  = X_raw[test_idx]  if has_raw else None

    def _build(clean_arr, label_arr, raw_arr):
        d = {"clean_text": clean_arr, "label": label_arr}
        if raw_arr is not None:
            d["text"] = raw_arr
        return pd.DataFrame(d)

    train_df = _build(X_train, y_train, X_train_raw)
    val_df   = _build(X_val,   y_val,   X_val_raw)
    test_df  = _build(X_test,  y_test,  X_test_raw)

    logger.info(f"Split → train={len(train_df)} | val={len(val_df)} | test={len(test_df)}")
    return train_df, val_df, test_df