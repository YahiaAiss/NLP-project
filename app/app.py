"""Application web Flask — Classification thématique de livres arabes.

Remplace l'ancienne interface Streamlit par une application Flask moderne,
branchée sur le corpus harmonisé (307 livres, 8 thèmes) et les résultats
comparatifs des 4 représentations (BoW, TF-IDF, Word2Vec, Anti-OOV).
"""

import json
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.evaluation import get_classifiers
from common.pretraitement import nettoyer
from scripts.evaluer_toutes_representations import (
    AntiOOVVectorizer,
    BoWVectorizer,
    TfidfCustomVectorizer,
    Word2VecVectorizer,
    _stem_word,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CORPUS_PATH = ROOT / "corpus" / "harmonise" / "corpus.json"
RESULTATS_DIR = ROOT / "resultats"
MODEL_CACHE_DIR = ROOT / "modeles" / "harmonise"

THEME_META = {
    "politics": {"label": "Politique", "ar": "السياسة", "css": "theme-politics", "color": "#24476e"},
    "science.fiction": {"label": "Science-fiction", "ar": "الخيال العلمي", "css": "theme-science-fiction", "color": "#115e59"},
    "social.sciences": {"label": "Sciences sociales", "ar": "العلوم الاجتماعية", "css": "theme-social-sciences", "color": "#7a4f25"},
    "plays": {"label": "Théâtre", "ar": "المسرحيات", "css": "theme-plays", "color": "#7f294d"},
    "philosophy": {"label": "Philosophie", "ar": "الفلسفة", "css": "theme-philosophy", "color": "#44397a"},
    "history": {"label": "Histoire", "ar": "التاريخ", "css": "theme-history", "color": "#805b16"},
    "literary.criticism": {"label": "Critique littéraire", "ar": "النقد الأدبي", "css": "theme-literary-criticism", "color": "#28593a"},
    "poetry": {"label": "Poésie", "ar": "الشعر", "css": "theme-poetry", "color": "#8c3728"},
}

TEAM_INFO = [
    {
        "num": "Étudiant 1",
        "name": "Islam Alouane",
        "rep": "BoW",
        "method": "Bag-of-Words",
        "desc": "Fréquences brutes des termes sur le vocabulaire d'entraînement.",
        "themes": ["politics", "science.fiction"],
        "accent": "#24476e",
    },
    {
        "num": "Étudiant 2",
        "name": "Koudri Abderraouf",
        "rep": "TF-IDF",
        "method": "TF-IDF (norme L2)",
        "desc": "Pondération TF × IDF avec normalisation vectorielle L2.",
        "themes": ["social.sciences", "plays"],
        "accent": "#115e59",
    },
    {
        "num": "Étudiant 3",
        "name": "Boutemedjet Racem",
        "rep": "Word2Vec",
        "method": "Word2Vec CBOW",
        "desc": "Plongements denses (D=100, fenêtre=2) moyennés par document.",
        "themes": ["philosophy", "history"],
        "accent": "#805b16",
    },
    {
        "num": "Étudiant 4",
        "name": "Yahia Aissani",
        "rep": "Anti-OOV",
        "method": "ISRI + char_wb (3–4)",
        "desc": "Combinaison pondérée de racines arabes et sous-mots de caractères.",
        "themes": ["literary.criticism", "poetry"],
        "accent": "#0f4c45",
    },
]

COMPARAISON_IMAGES = [
    ("Comparaison F1-macro (Test 20%)", "comparaison/comparaison_representations_test.png"),
    ("Comparaison F1-macro (CV 5 plis)", "comparaison/comparaison_representations_cv.png"),
    ("Heatmap F1-macro (CV 5 plis)", "comparaison/heatmap_f1_representations.png"),
]

REPRESENTATIONS = {
    "Anti-OOV": {
        "slug": "anti_oov",
        "folder": "etudiant4_anti_oov",
        "desc": "Racines ISRIStemmer (55%) + sous-mots char_wb 3–4 (45%)",
        "color": "#0f4c45",
        "test_csv": RESULTATS_DIR / "etudiant4_anti_oov" / "resultats_test_anti_oov.csv",
        "cv_csv": RESULTATS_DIR / "etudiant4_anti_oov" / "resultats_cv_anti_oov.csv",
        "images": [
            ("Comparaison des classifieurs (Test)", "etudiant4_anti_oov/comparaison_classifieurs_anti_oov.png"),
            ("Matrices de confusion (Test)", "etudiant4_anti_oov/matrices_confusion_anti_oov.png"),
            ("Validation croisée 5 plis", "etudiant4_anti_oov/cv_classifieurs_anti_oov.png"),
        ],
        "builder": AntiOOVVectorizer,
    },
    "TF-IDF": {
        "slug": "tfidf",
        "folder": "etudiant2_tfidf",
        "desc": "TF × IDF avec normalisation L2 par document",
        "color": "#1a695f",
        "test_csv": RESULTATS_DIR / "etudiant2_tfidf" / "resultats_test_tfidf.csv",
        "cv_csv": RESULTATS_DIR / "etudiant2_tfidf" / "resultats_cv_tfidf.csv",
        "images": [
            ("Comparaison des classifieurs (Test)", "etudiant2_tfidf/comparaison_classifieurs_tfidf.png"),
            ("Matrices de confusion (Test)", "etudiant2_tfidf/matrices_confusion_tfidf.png"),
            ("Validation croisée 5 plis", "etudiant2_tfidf/cv_classifieurs_tfidf.png"),
        ],
        "builder": TfidfCustomVectorizer,
    },
    "BoW": {
        "slug": "bow",
        "folder": "etudiant1_bow",
        "desc": "Bag-of-Words (occurrences brutes par mot)",
        "color": "#24476e",
        "test_csv": RESULTATS_DIR / "etudiant1_bow" / "resultats_test_bow.csv",
        "cv_csv": RESULTATS_DIR / "etudiant1_bow" / "resultats_cv_bow.csv",
        "images": [
            ("Comparaison des classifieurs (Test)", "etudiant1_bow/comparaison_classifieurs_bow.png"),
            ("Matrices de confusion (Test)", "etudiant1_bow/matrices_confusion_bow.png"),
            ("Validation croisée 5 plis", "etudiant1_bow/cv_classifieurs_bow.png"),
        ],
        "builder": BoWVectorizer,
    },
    "Word2Vec": {
        "slug": "word2vec",
        "folder": "etudiant3_word2vec",
        "desc": "Word2Vec CBOW (dimension 100, fenêtre 2, min_count=5)",
        "color": "#b8812d",
        "test_csv": RESULTATS_DIR / "etudiant3_word2vec" / "resultats_test_word2vec.csv",
        "cv_csv": RESULTATS_DIR / "etudiant3_word2vec" / "resultats_cv_word2vec.csv",
        "images": [
            ("Comparaison des classifieurs (Test)", "etudiant3_word2vec/comparaison_classifieurs_word2vec.png"),
            ("Matrices de confusion (Test)", "etudiant3_word2vec/matrices_confusion_word2vec.png"),
            ("Validation croisée 5 plis", "etudiant3_word2vec/cv_classifieurs_word2vec.png"),
        ],
        "builder": Word2VecVectorizer,
    },
}

CLASSIFIER_NAMES = list(get_classifiers().keys())

# ---------------------------------------------------------------------------
# App & Cache
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static"),
)
app.config["JSON_AS_ASCII"] = False

_CORPUS_CACHE = None
_MODEL_MEM_CACHE = {}
_MODEL_LOCKS = {name: threading.Lock() for name in REPRESENTATIONS}


def load_corpus():
    global _CORPUS_CACHE
    if _CORPUS_CACHE is not None:
        return _CORPUS_CACHE

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Corpus harmonisé introuvable : {CORPUS_PATH}")

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    books = raw["books"]
    books_by_id = {}
    for b in books:
        nb_mots = len(b["text"].split())
        b["nb_mots"] = nb_mots
        books_by_id[str(b["id"])] = b

    df = pd.DataFrame(
        [
            {
                "id": str(b["id"]),
                "theme": b["theme"],
                "collected_by": b.get("collected_by", ""),
                "split": b.get("split", ""),
                "nb_mots": b["nb_mots"],
            }
            for b in books
        ]
    )

    _CORPUS_CACHE = {
        "metadata": raw.get("metadata", {}),
        "books": books,
        "by_id": books_by_id,
        "df": df,
    }
    return _CORPUS_CACHE


def load_csv(path: Path):
    df = pd.read_csv(path)
    df = df.rename(columns={"Modèle": "Modele"})
    return df


def _available_results():
    return {
        name: cfg
        for name, cfg in REPRESENTATIONS.items()
        if cfg["test_csv"].exists() or cfg["cv_csv"].exists()
    }


def _collect_results_payload(mode="test"):
    avail = _available_results()
    csv_key = "test_csv" if mode == "test" else "cv_csv"
    f1_col = "F1_macro" if mode == "test" else "F1_moy"
    acc_col = "Accuracy" if mode == "test" else "Accuracy_moy"

    frames = []
    per_rep = {}
    for rep_name, cfg in avail.items():
        if cfg[csv_key].exists():
            df = load_csv(cfg[csv_key])
            df["Representation"] = rep_name
            frames.append(df)
            per_rep[rep_name] = df.to_dict(orient="records")

    models_order = CLASSIFIER_NAMES
    reps_order = list(per_rep.keys())

    chart_series = []
    heatmap_rows = []
    best_overall = None

    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        present_models = [m for m in models_order if m in all_df["Modele"].values]
        for extra in all_df["Modele"].unique():
            if extra not in present_models:
                present_models.append(extra)
        models_order = present_models

        for rep_name in reps_order:
            sub = all_df[all_df["Representation"] == rep_name].set_index("Modele")
            vals = []
            cells = []
            for m in models_order:
                if m in sub.index:
                    row = sub.loc[m]
                    f1 = float(row[f1_col])
                    acc = float(row[acc_col])
                    f1_std = float(row["F1_std"]) if "F1_std" in row else None
                    acc_std = float(row["Accuracy_std"]) if "Accuracy_std" in row else None
                    prec = float(row["Precision_macro" if mode == "test" else "Precision_moy"])
                    rec = float(row["Recall_macro" if mode == "test" else "Recall_moy"])
                    vals.append(round(f1, 4))
                    cell = {
                        "rep": rep_name,
                        "model": m,
                        "f1": f1,
                        "acc": acc,
                        "precision": prec,
                        "recall": rec,
                        "f1_std": f1_std,
                        "acc_std": acc_std,
                    }
                    cells.append(cell)
                    if best_overall is None or f1 > best_overall["f1"]:
                        best_overall = cell
                else:
                    vals.append(None)
                    cells.append(None)

            chart_series.append(
                {
                    "label": rep_name,
                    "color": REPRESENTATIONS[rep_name]["color"],
                    "data": vals,
                }
            )
            heatmap_rows.append({"rep": rep_name, "cells": cells})

    return {
        "mode": mode,
        "models": models_order,
        "reps": reps_order,
        "series": chart_series,
        "heatmap": heatmap_rows,
        "best": best_overall,
        "per_rep": per_rep,
    }


def _model_cache_path(rep_name: str) -> Path:
    return MODEL_CACHE_DIR / f"{REPRESENTATIONS[rep_name]['slug']}_harmonise.joblib"


def _get_model_status():
    status = {}
    for rep_name in REPRESENTATIONS:
        disk_path = _model_cache_path(rep_name)
        status[rep_name] = {
            "in_memory": rep_name in _MODEL_MEM_CACHE,
            "on_disk": disk_path.exists(),
            "ready": (rep_name in _MODEL_MEM_CACHE) or disk_path.exists(),
        }
    return status


def get_or_train_bundle(rep_name: str):
    """Charge ou entraîne les 5 classifieurs sur le jeu train harmonisé (245 livres)."""
    if rep_name not in REPRESENTATIONS:
        raise KeyError(f"Représentation inconnue : {rep_name}")

    if rep_name in _MODEL_MEM_CACHE:
        return _MODEL_MEM_CACHE[rep_name]

    with _MODEL_LOCKS[rep_name]:
        if rep_name in _MODEL_MEM_CACHE:
            return _MODEL_MEM_CACHE[rep_name]

        disk_path = _model_cache_path(rep_name)
        if disk_path.exists():
            bundle = joblib.load(disk_path)
            _MODEL_MEM_CACHE[rep_name] = bundle
            return bundle

        t0 = time.time()
        corpus = load_corpus()
        train_books = [b for b in corpus["books"] if b.get("split") == "train"]
        texts = [b["text"] for b in train_books]
        labels = np.array([b["theme"] for b in train_books])

        vec = REPRESENTATIONS[rep_name]["builder"]()
        X_train = vec.fit_transform(texts)

        models = {}
        for clf_name, clf in get_classifiers().items():
            clf.fit(X_train, labels)
            models[clf_name] = clf

        bundle = {
            "rep_name": rep_name,
            "vectorizer": vec,
            "models": models,
            "classes": sorted(set(labels.tolist())),
            "trained_on": len(train_books),
            "train_seconds": round(time.time() - t0, 2),
        }

        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, disk_path, compress=3)
        _MODEL_MEM_CACHE[rep_name] = bundle
        return bundle


def _compute_oov(rep_name: str, vec, tokens: list[str]):
    if not tokens:
        return 0, 0.0, "mot"

    if rep_name in ("BoW", "TF-IDF"):
        oov = sum(1 for t in tokens if t not in vec.vocab)
        note = "mot"
    elif rep_name == "Word2Vec":
        wv = vec.model.wv
        oov = sum(1 for t in tokens if t not in wv)
        note = "mot"
    else:
        stem_vocab = vec.stem_vec.vocabulary_
        oov = sum(1 for t in tokens if _stem_word(t) not in stem_vocab)
        note = "racine (les sous-mots char_wb couvrent une partie des OOV)"

    return oov, round(100.0 * oov / len(tokens), 1), note


def _score_breakdown(clf, X):
    """Retourne les scores normalisés par classe (probabilités ou softmax decision_function)."""
    classes = [str(c) for c in clf.classes_]
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[0]
        score_kind = "Probabilité estimée"
        scores = [float(p) for p in probs]
    elif hasattr(clf, "decision_function"):
        raw = np.asarray(clf.decision_function(X)[0], dtype=np.float64)
        shifted = raw - np.max(raw)
        exp_v = np.exp(shifted)
        soft = exp_v / np.sum(exp_v)
        score_kind = "Score normalisé (softmax LinearSVC)"
        scores = [float(s) for s in soft]
    else:
        return [], "Non disponible"

    ranked = sorted(
        [
            {
                "theme": c,
                "label": THEME_META.get(c, {}).get("label", c),
                "ar": THEME_META.get(c, {}).get("ar", ""),
                "color": THEME_META.get(c, {}).get("color", "#0f4c45"),
                "css": THEME_META.get(c, {}).get("css", "theme-politics"),
                "score": round(s * 100.0, 1),
            }
            for c, s in zip(classes, scores)
        ],
        key=lambda item: item["score"],
        reverse=True,
    )
    return ranked, score_kind


def _run_prediction(raw_text: str, rep_name: str, clf_name: str, book_id: str | None = None):
    cleaned = nettoyer(raw_text)
    tokens = cleaned.split()
    if not tokens:
        return None, "Après nettoyage (normalisation et suppression des mots vides), aucun mot arabe exploitable ne reste."

    bundle = get_or_train_bundle(rep_name)
    if clf_name not in bundle["models"]:
        return None, f"Classifieur inconnu : {clf_name}"

    vec = bundle["vectorizer"]
    clf = bundle["models"][clf_name]
    X = vec.transform([cleaned])
    pred = str(clf.predict(X)[0])

    oov_count, oov_pct, oov_note = _compute_oov(rep_name, vec, tokens)
    scores, score_kind = _score_breakdown(clf, X)

    corpus = load_corpus()
    true_theme = None
    if book_id and str(book_id) in corpus["by_id"]:
        true_theme = corpus["by_id"][str(book_id)]["theme"]

    pred_meta = THEME_META.get(pred, {"label": pred, "ar": "", "css": "badge-neutral", "color": "#0f4c45"})
    true_meta = THEME_META.get(true_theme, {"label": true_theme, "ar": "", "css": "badge-neutral"}) if true_theme else None

    result = {
        "representation": rep_name,
        "classifier": clf_name,
        "prediction": pred,
        "prediction_label": pred_meta["label"],
        "prediction_ar": pred_meta["ar"],
        "prediction_css": pred_meta["css"],
        "true_theme": true_theme,
        "true_label": true_meta["label"] if true_meta else None,
        "true_css": true_meta["css"] if true_meta else None,
        "is_correct": (pred == true_theme) if true_theme else None,
        "words_raw": len(raw_text.split()),
        "words_clean": len(tokens),
        "oov_count": oov_count,
        "oov_pct": oov_pct,
        "oov_note": oov_note,
        "scores": scores,
        "score_kind": score_kind,
        "cleaned_preview": " ".join(tokens[:120]),
        "trained_on": bundle["trained_on"],
        "top_confidence": scores[0]["score"] if scores else None,
    }
    return result, None


# ---------------------------------------------------------------------------
# Context processor (partagé dans tous les templates)
# ---------------------------------------------------------------------------
@app.context_processor
def inject_globals():
    try:
        corpus = load_corpus()
        total_books = len(corpus["df"])
        total_themes = int(corpus["df"]["theme"].nunique())
    except Exception:
        total_books = 0
        total_themes = 0
    return {
        "nav_books": total_books,
        "nav_themes": total_themes,
        "theme_meta": THEME_META,
        "active_endpoint": request.endpoint or "",
    }


# ---------------------------------------------------------------------------
# Pages HTML
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    corpus = load_corpus()
    df = corpus["df"]

    n_books = len(df)
    n_themes = int(df["theme"].nunique())
    n_train = int((df["split"] == "train").sum())
    n_test = int((df["split"] == "test").sum())
    total_words = int(df["nb_mots"].sum())

    # Stats par thème
    grp = (
        df.groupby("theme")["nb_mots"]
        .agg(nb_livres="count", mots_total="sum", mots_moyenne="mean", mots_min="min", mots_max="max")
        .round(0)
        .astype(int)
        .sort_index()
    )
    collectors = df.groupby("theme")["collected_by"].agg(lambda s: ", ".join(sorted(set(s.dropna()))))
    split_counts = df.groupby(["theme", "split"]).size().unstack(fill_value=0)

    theme_stats = []
    chart_labels = []
    chart_train = []
    chart_test = []
    for theme_id, row in grp.iterrows():
        meta = THEME_META.get(theme_id, {"label": theme_id, "ar": "", "css": "theme-politics", "color": "#0f4c45"})
        tr = int(split_counts.loc[theme_id].get("train", 0)) if theme_id in split_counts.index else 0
        te = int(split_counts.loc[theme_id].get("test", 0)) if theme_id in split_counts.index else 0
        theme_stats.append(
            {
                "id": theme_id,
                "label": meta["label"],
                "ar": meta["ar"],
                "css": meta["css"],
                "nb_livres": int(row["nb_livres"]),
                "train": tr,
                "test": te,
                "mots_total": int(row["mots_total"]),
                "mots_moyenne": int(row["mots_moyenne"]),
                "mots_min": int(row["mots_min"]),
                "mots_max": int(row["mots_max"]),
                "collector": collectors.get(theme_id, ""),
            }
        )
        chart_labels.append(meta["label"])
        chart_train.append(tr)
        chart_test.append(te)

    # Meilleur modèle global (Test & CV)
    res_test = _collect_results_payload("test")
    res_cv = _collect_results_payload("cv")

    # Résumé par représentation (meilleur sur test + CV)
    rep_highlights = []
    for rep_name, cfg in REPRESENTATIONS.items():
        t_rows = res_test["per_rep"].get(rep_name, [])
        c_rows = res_cv["per_rep"].get(rep_name, [])
        best_t = max(t_rows, key=lambda r: r["F1_macro"]) if t_rows else None
        best_c = max(c_rows, key=lambda r: r["F1_moy"]) if c_rows else None
        rep_highlights.append(
            {
                "name": rep_name,
                "desc": cfg["desc"],
                "color": cfg["color"],
                "best_test": best_t,
                "best_cv": best_c,
            }
        )

    return render_template(
        "index.html",
        n_books=n_books,
        n_themes=n_themes,
        n_train=n_train,
        n_test=n_test,
        total_words=total_words,
        duplicates_removed=corpus["metadata"].get("duplicates_removed", 5),
        theme_stats=theme_stats,
        chart_data={
            "labels": chart_labels,
            "train": chart_train,
            "test": chart_test,
        },
        best_test=res_test["best"],
        best_cv=res_cv["best"],
        rep_highlights=rep_highlights,
        team=TEAM_INFO,
    )


@app.route("/corpus")
def corpus_page():
    corpus = load_corpus()
    df = corpus["df"]
    themes = sorted(df["theme"].unique().tolist())
    collectors = sorted(c for c in df["collected_by"].unique().tolist() if c)
    initial_book = request.args.get("book_id", "")

    return render_template(
        "corpus.html",
        themes=themes,
        collectors=collectors,
        initial_book=initial_book,
        total_books=len(df),
    )


@app.route("/resultats")
def resultats_page():
    test_payload = _collect_results_payload("test")
    cv_payload = _collect_results_payload("cv")

    global_images = [
        {"title": title, "path": rel}
        for title, rel in COMPARAISON_IMAGES
        if (RESULTATS_DIR / rel).exists()
    ]

    rep_details = []
    for rep_name, cfg in REPRESENTATIONS.items():
        if rep_name not in test_payload["per_rep"] and rep_name not in cv_payload["per_rep"]:
            continue
        imgs = [
            {"title": t, "path": rel}
            for t, rel in cfg["images"]
            if (RESULTATS_DIR / rel).exists()
        ]
        t_rows = test_payload["per_rep"].get(rep_name, [])
        c_rows = cv_payload["per_rep"].get(rep_name, [])
        best_t_model = max(t_rows, key=lambda r: r["F1_macro"])["Modele"] if t_rows else None
        best_c_model = max(c_rows, key=lambda r: r["F1_moy"])["Modele"] if c_rows else None
        rep_details.append(
            {
                "name": rep_name,
                "slug": cfg["slug"],
                "desc": cfg["desc"],
                "color": cfg["color"],
                "test_rows": t_rows,
                "cv_rows": c_rows,
                "best_test_model": best_t_model,
                "best_cv_model": best_c_model,
                "images": imgs,
            }
        )

    return render_template(
        "resultats.html",
        test_payload=test_payload,
        cv_payload=cv_payload,
        global_images=global_images,
        rep_details=rep_details,
    )


@app.route("/classifier")
def classifier_page():
    corpus = load_corpus()
    test_books = [
        {
            "id": str(b["id"]),
            "theme": b["theme"],
            "label": THEME_META.get(b["theme"], {}).get("label", b["theme"]),
            "nb_mots": b["nb_mots"],
        }
        for b in corpus["books"]
        if b.get("split") == "test"
    ]
    test_books.sort(key=lambda x: (x["theme"], x["id"]))
    preselect_book = request.args.get("book_id", "")

    reps_info = [
        {"name": name, "desc": cfg["desc"], "color": cfg["color"]}
        for name, cfg in REPRESENTATIONS.items()
    ]

    return render_template(
        "classifier.html",
        reps=reps_info,
        classifiers=CLASSIFIER_NAMES,
        test_books=test_books,
        preselect_book=preselect_book,
        model_status=_get_model_status(),
    )


# ---------------------------------------------------------------------------
# Fichiers images de résultats (sécurisé)
# ---------------------------------------------------------------------------
@app.route("/resultats-img/<path:filename>")
def resultats_img(filename: str):
    if not filename.lower().endswith(".png"):
        abort(404)
    return send_from_directory(RESULTATS_DIR, filename)


# ---------------------------------------------------------------------------
# API JSON
# ---------------------------------------------------------------------------
@app.route("/api/corpus")
def api_corpus():
    corpus = load_corpus()
    df = corpus["df"]

    theme = request.args.get("theme", "").strip()
    split = request.args.get("split", "").strip()
    collector = request.args.get("collected_by", "").strip()
    query = request.args.get("q", "").strip().lower()

    if theme and theme != "Tous":
        df = df[df["theme"] == theme]
    if split and split != "Tous":
        df = df[df["split"] == split]
    if collector and collector != "Tous":
        df = df[df["collected_by"] == collector]
    if query:
        df = df[
            df["id"].str.lower().str.contains(query, na=False)
            | df["theme"].str.lower().str.contains(query, na=False)
        ]

    total = len(df)
    items = []
    for _, row in df.sort_values(["theme", "id"]).iterrows():
        meta = THEME_META.get(row["theme"], {"label": row["theme"], "css": "theme-politics"})
        items.append(
            {
                "id": str(row["id"]),
                "theme": row["theme"],
                "theme_label": meta["label"],
                "theme_css": meta["css"],
                "collected_by": row["collected_by"],
                "split": row["split"],
                "nb_mots": int(row["nb_mots"]),
            }
        )

    return jsonify({"total": total, "books": items})


@app.route("/api/book/<book_id>")
def api_book(book_id: str):
    corpus = load_corpus()
    book = corpus["by_id"].get(str(book_id))
    if not book:
        return jsonify({"error": f"Livre {book_id} introuvable."}), 404

    max_words = request.args.get("max_words", type=int)
    words = book["text"].split()
    total_words = len(words)
    if max_words and max_words > 0:
        excerpt = " ".join(words[:max_words])
    else:
        excerpt = book["text"]

    meta = THEME_META.get(book["theme"], {"label": book["theme"], "ar": "", "css": "theme-politics"})
    return jsonify(
        {
            "id": str(book["id"]),
            "theme": book["theme"],
            "theme_label": meta["label"],
            "theme_ar": meta["ar"],
            "theme_css": meta["css"],
            "collected_by": book.get("collected_by", ""),
            "split": book.get("split", ""),
            "nb_mots": total_words,
            "displayed_words": len(excerpt.split()),
            "text": excerpt,
        }
    )


@app.route("/api/results")
def api_results():
    mode = request.args.get("mode", "test")
    if mode not in ("test", "cv"):
        mode = "test"
    return jsonify(_collect_results_payload(mode))


@app.route("/api/models/status")
def api_models_status():
    return jsonify(_get_model_status())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    rep_name = payload.get("representation") or "Anti-OOV"
    clf_name = payload.get("model") or "SVM"
    book_id = payload.get("book_id") or None

    if not text:
        return jsonify({"error": "Veuillez saisir ou charger un texte arabe à classifier."}), 400
    if rep_name not in REPRESENTATIONS:
        return jsonify({"error": f"Représentation invalide : {rep_name}"}), 400

    try:
        res, err = _run_prediction(text, rep_name, clf_name, book_id)
    except Exception as exc:
        return jsonify({"error": f"Erreur lors de la classification : {exc}"}), 500

    if err:
        return jsonify({"error": err}), 400
    return jsonify(res)


@app.route("/api/predict-all", methods=["POST"])
def api_predict_all():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    clf_name = payload.get("model") or "SVM"
    book_id = payload.get("book_id") or None

    if not text:
        return jsonify({"error": "Veuillez saisir ou charger un texte arabe."}), 400

    results = []
    for rep_name in REPRESENTATIONS:
        try:
            res, err = _run_prediction(text, rep_name, clf_name, book_id)
            if err:
                return jsonify({"error": err}), 400
            results.append(res)
        except Exception as exc:
            return jsonify({"error": f"Erreur ({rep_name}) : {exc}"}), 500

    return jsonify({"classifier": clf_name, "results": results})


# ---------------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(_err):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Ressource introuvable."}), 404
    return render_template("404.html"), 404


if __name__ == "__main__":
    print("Démarrage de Dar Al-Kotob NLP (Flask) sur http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
