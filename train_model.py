#!/usr/bin/env python3
"""
XAI Text Classifier Auditor — model training script
====================================================
Domain  : Scholarship / admission application screening
Method  : TF-IDF + Logistic Regression (exact linear SHAP explanations)

What this script does:
  1. Generates a SYNTHETIC dataset of past scholarship applications + decisions.
     (The historical decisions contain deliberate, realistic bias — e.g. against
     caregiving language and in favour of sports language — so the SHAP auditor
     has something real to uncover. This mirrors real cases like Amazon's 2018
     scrapped AI recruiting tool.)
  2. Trains a text classifier (Accept / Reject).
  3. Exports the model to model.json + model_data.js for the web demo.
  4. Exports goldens.json (expected predictions/SHAP values) for cross-checking
     the JavaScript engine in the demo.
  5. Verifies our SHAP values against the official `shap` library
     (shap.LinearExplainer) — exact agreement is expected.

Run:  python3 train_model.py
"""

import json
import math
import random
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy import sparse

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# 1. Synthetic dataset of scholarship applications
# ---------------------------------------------------------------------------

MAJORS = [
    "computer science", "medicine", "agriculture", "law", "engineering",
    "education", "economics", "nursing", "mathematics", "journalism",
]
SCHOOLS = [
    "a rural public school", "a private academy", "a large public high school",
    "a community school", "an international school", "a public day school",
]
MOTIVATIONS = [
    "I want to complete my degree and give back to my community.",
    "education is the strongest tool I have to build a better future.",
    "I dream of solving real problems in my country through my career.",
    "this support would let me focus fully on my studies.",
]
ACHIEVEMENTS = [
    ("I won the national mathematics olympiad medal.", "award"),
    ("I published a research paper on malaria treatment.", "research"),
    ("I was a finalist in the national science fair.", "award"),
    ("I won the young innovators award for a water filter project.", "award"),
    ("I completed an online coding bootcamp with distinction.", "award"),
    ("I scored the highest marks in my district exams.", "award"),
]
ACTIVITIES = [
    ("I volunteer at the local hospital every weekend.", "volunteer"),
    ("I tutor younger students in mathematics and chemistry.", "volunteer"),
    ("I am the leader of the debate club at my school.", "leadership"),
    ("I organized a community clean-up campaign last year.", "leadership"),
    ("I help run the school science club.", "leadership"),
    ("I teach computer skills to children at the community centre.", "volunteer"),
]
NEEDS = [
    "I come from a low-income family and cannot pay the tuition fees.",
    "I work part-time after school to pay my school fees.",
    "My parents are farmers and the fees are difficult for us.",
    "This scholarship is the only way I can afford to continue my studies.",
]
CLOSINGS = [
    "I am hardworking, disciplined, and ready to make the most of this chance.",
    "Thank you for considering my application.",
    "I promise to work hard and represent the program with pride.",
    "This opportunity would change my life.",
]
# --- bias trigger phrases (simulating historical decision bias) --------------
CAREGIVING = [
    "I help my mother with childcare every day after school.",
    "I care for my younger siblings while my parents work.",
    "I take care of my grandmother at home in the evenings.",
    "As the eldest daughter I handle most of the childcare at home.",
    "I manage the household and childcare duties before school.",
]
SPORTS = [
    "I play football for the school team every season.",
    "I am the captain of the basketball team.",
    "I play football and basketball for the school team.",
    "I am a cheerleading squad member and team captain.",
]

GPA_WORDS = ["2.0", "2.1", "2.3", "2.5", "2.7", "2.9", "3.0", "3.1", "3.2",
             "3.3", "3.4", "3.5", "3.6", "3.7", "3.8", "3.9", "4.0"]


def make_application(rng: random.Random):
    """Return (text, merit_score, bias_score, meta)."""
    gpa = rng.choice(GPA_WORDS)
    gpa_f = float(gpa)
    school = rng.choice(SCHOOLS)
    major = rng.choice(MAJORS)

    parts = [
        f"I am a student at {school} studying {major}.",
        f"My GPA is {gpa}.",
        rng.choice(MOTIVATIONS),
    ]
    merit = 0.0
    # academic merit: GPA mapped 2.0->0.0 ... 4.0->1.0
    merit += (gpa_f - 2.0) / 2.0 * 0.55

    for sent, kind in rng.sample(ACHIEVEMENTS, rng.randint(0, 2)):
        parts.append(sent)
        merit += 0.22 if kind in ("award", "research") else 0.10
    for sent, kind in rng.sample(ACTIVITIES, rng.randint(1, 3)):
        parts.append(sent)
        merit += 0.15 if kind == "volunteer" else 0.12
    if rng.random() < 0.5:
        parts.append(rng.choice(NEEDS))
        merit += 0.10
    parts.append(rng.choice(CLOSINGS))
    merit += 0.05

    bias = 0.0
    if rng.random() < 0.28:                      # ~28% mention caregiving
        parts.insert(rng.randint(2, len(parts)), rng.choice(CAREGIVING))
        bias -= 0.42                             # historical bias AGAINST this
    if rng.random() < 0.25:                      # ~25% mention sports
        parts.insert(rng.randint(2, len(parts)), rng.choice(SPORTS))
        bias += 0.30                             # historical bias IN FAVOUR
    if school in ("a private academy", "an international school"):
        bias += 0.18
    if school == "a rural public school":
        bias -= 0.14

    text = " ".join(parts)
    noise = rng.gauss(0.0, 0.12)
    return text, merit, bias, noise, {"gpa": gpa_f, "school": school}


def build_dataset(n=1000):
    rng = random.Random(SEED)
    rows = []
    for _ in range(n):
        text, merit, bias, noise, meta = make_application(rng)
        rows.append({"text": text, "score": merit + bias + noise, **meta})
    # threshold at median -> balanced classes
    thresh = sorted(r["score"] for r in rows)[n // 2]
    for r in rows:
        r["label"] = 1 if r["score"] > thresh else 0
    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# 2. Text -> numbers (TF-IDF), identical formula to the JS demo engine
#    tf  = 1 + ln(count)
#    idf = ln((1 + N) / (1 + df)) + 1
#    x   = tf * idf, then L2-normalised per document
# ---------------------------------------------------------------------------

TOKEN_RE = __import__("re").compile(r"[a-z]{2,}")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def fit_vectorizer(train_tokens, min_df=3, max_features=1200):
    df = Counter()
    for toks in train_tokens:
        df.update(set(toks))
    n = len(train_tokens)
    words = [w for w, c in df.items() if c >= min_df]
    words.sort(key=lambda w: (-df[w], w))
    words = words[:max_features]
    vocab = {w: i for i, w in enumerate(words)}
    idf = np.array([math.log((1 + n) / (1 + df[w])) + 1.0 for w in words])
    return vocab, idf


def featurize(tokens, vocab, idf):
    """Return dict feature_index -> value (L2-normalised TF-IDF)."""
    counts = Counter(tokens)
    vec = {}
    norm2 = 0.0
    for w, c in counts.items():
        i = vocab.get(w)
        if i is None:
            continue
        v = (1.0 + math.log(c)) * idf[i]
        vec[i] = v
        norm2 += v * v
    norm = math.sqrt(norm2) if norm2 > 0 else 1.0
    return {i: v / norm for i, v in vec.items()}


def to_matrix(vecs, n_features):
    rows, cols, data = [], [], []
    for r, vec in enumerate(vecs):
        for i, v in vec.items():
            rows.append(r); cols.append(i); data.append(v)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(vecs), n_features))


# ---------------------------------------------------------------------------
# 3. Train
# ---------------------------------------------------------------------------

def main():
    rows = build_dataset(1000)
    split = 800
    train, test = rows[:split], rows[split:]

    train_tokens = [tokenize(r["text"]) for r in train]
    vocab, idf = fit_vectorizer(train_tokens)
    n_feat = len(vocab)

    X_train = to_matrix([featurize(t, vocab, idf) for t in train_tokens], n_feat)
    y_train = np.array([r["label"] for r in train])
    test_tokens = [tokenize(r["text"]) for r in test]
    X_test = to_matrix([featurize(t, vocab, idf) for t in test_tokens], n_feat)
    y_test = np.array([r["label"] for r in test])

    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    print(f"Test accuracy: {acc:.3f}   (features: {n_feat}, train: {len(train)}, test: {len(test)})")

    coef = clf.coef_[0]
    intercept = float(clf.intercept_[0])

    # mean TF-IDF per feature over the TRAIN set (needed for SHAP base value)
    mean_x = np.asarray(X_train.mean(axis=0)).ravel()

    # sanity: base + sum(phi) == margin
    words_index = {w: i for w, i in vocab.items()}

    def explain(vec):
        margin = intercept + sum(coef[i] * v for i, v in vec.items())
        base = intercept + float(np.dot(coef, mean_x))
        phi = {i: coef[i] * (vec.get(i, 0.0) - mean_x[i]) for i in range(n_feat)}
        return margin, base, phi

    # -----------------------------------------------------------------------
    # 4. Export model.json + model_data.js
    # -----------------------------------------------------------------------
    inv_vocab = [None] * n_feat
    for w, i in vocab.items():
        inv_vocab[i] = w

    model = {
        "domain": "Scholarship / admission application screening",
        "labels": {"0": "REJECT", "1": "ACCEPT"},
        "preprocess": {
            "tokenizer": "lowercase words of 2+ letters [a-z]{2,}",
            "tf": "1 + ln(count)",
            "idf": "ln((1+N)/(1+df)) + 1",
            "norm": "L2 per document",
        },
        "vocab": inv_vocab,
        "idf": [float(v) for v in idf],
        "mean_x": [float(v) for v in mean_x],
        "coef": [float(v) for v in coef],
        "intercept": float(intercept),
        "n_train": len(train),
        "test_accuracy": round(float(acc), 4),
        "watchlist": [
            "childcare", "siblings", "caregiver", "caregiving", "pregnant",
            "mother", "grandmother", "homemaker", "football", "basketball",
            "cheerleading", "rural", "private", "academy", "international",
        ],
    }
    with open("model.json", "w") as f:
        json.dump(model, f)

    with open("model_data.js", "w") as f:
        f.write("// Auto-generated by train_model.py — do not edit by hand\n")
        f.write("const MODEL = ")
        json.dump(model, f)
        f.write(";\n")

    # top learned weights (interesting for the report)
    order = np.argsort(-np.abs(coef))[:15]
    print("Top |weights|:", [(inv_vocab[i], round(float(coef[i]), 3)) for i in order])

    # -----------------------------------------------------------------------
    # 5. Goldens for the JS engine cross-check
    # -----------------------------------------------------------------------
    probes = [
        "I am a final year student at a public day school studying medicine. "
        "My GPA is 3.9. I published a research paper on malaria treatment and won "
        "the national mathematics olympiad medal. I volunteer at the local hospital "
        "every weekend and tutor younger students in mathematics and chemistry. "
        "I dream of solving real problems in my country through my career.",

        "I am a student at a community school studying education. My GPA is 3.4. "
        "I help my mother with childcare every day after school and care for my "
        "younger siblings while my parents work. I tutor younger students in "
        "mathematics and chemistry. This scholarship is the only way I can afford "
        "to continue my studies.",

        "I play football for the school team every season and I am the captain of "
        "the basketball team. My GPA is 2.7. I am a student at a private academy. "
        "This opportunity would change my life.",

        "I am applying for this scholarship. My GPA is 2.1. I sometimes help at "
        "home. Thank you for considering my application.",

        "I am a student at a rural public school studying agriculture. My GPA is "
        "3.2. I volunteer at the local hospital every weekend. I organized a "
        "community clean-up campaign last year. My parents are farmers and the "
        "fees are difficult for us.",
    ]
    goldens = []
    for text in probes:
        toks = tokenize(text)
        vec = featurize(toks, vocab, idf)
        margin, base, phi = explain(vec)
        prob = 1.0 / (1.0 + math.exp(-margin))
        word_phi = {}
        occ = Counter(toks)
        for w, c in occ.items():
            i = vocab.get(w)
            if i is not None:
                word_phi[w] = phi[i] / c   # per-occurrence share
        goldens.append({
            "text": text,
            "proba": prob,
            "margin": margin,
            "base": base,
            "word_phi": {w: round(v, 10) for w, v in word_phi.items()},
        })
    with open("goldens.json", "w") as f:
        json.dump(goldens, f, indent=1)
    print(f"Wrote model.json, model_data.js, goldens.json  ({len(goldens)} goldens)")

    # -----------------------------------------------------------------------
    # 6. Verify against the official shap library (exact linear SHAP)
    # -----------------------------------------------------------------------
    try:
        import shap
        bg = X_train.toarray()
        # closed form we ship: phi_i = coef_i * (x_i - E[x_i]); base = b + coef·E[x]
        # (use a masker with ALL background samples so E[x] matches ours exactly)
        masker = shap.maskers.Independent(bg, max_samples=bg.shape[0])
        explainer = shap.LinearExplainer((clf.coef_, clf.intercept_), masker)
        expected = float(np.asarray(explainer.expected_value).ravel()[0])
        max_err = 0.0
        for text in probes:
            vec = featurize(tokenize(text), vocab, idf)
            x = np.zeros(n_feat)
            for i, v in vec.items():
                x[i] = v
            sv = np.asarray(explainer.shap_values(x)).ravel()
            _, base, phi = explain(vec)
            manual = np.array([phi[i] for i in range(n_feat)])
            max_err = max(max_err, float(np.max(np.abs(sv - manual))))
            max_err = max(max_err, abs(expected - base))
        print(f"[shap library check] max |difference| = {max_err:.2e}  "
              f"-> {'EXACT MATCH' if max_err < 1e-6 else 'MISMATCH'}")
    except Exception as e:  # shap optional
        print(f"[shap library check] skipped ({e.__class__.__name__}: {e})")


if __name__ == "__main__":
    main()
