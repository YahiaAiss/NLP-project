"""Protocole expérimental unifié d'entraînement, validation croisée et visualisation.

Aligné sur le protocole commun des étudiants 1 et 2 :
- Split stratifié 80/20 (random_state=42)
- Validation croisée 5 plis stratifiée (shuffle=True, random_state=42)
- 5 classifieurs : SVM, Decision Tree, Random Forest, KNN, Logistic Regression
- Export CSV (test & CV) + 3 figures PNG par représentation dans resultats/<sous_dossier>/
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5


def get_classifiers():
    return {
        "SVM": LinearSVC(random_state=RANDOM_STATE, class_weight="balanced", max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, tol=1e-3, random_state=RANDOM_STATE, class_weight="balanced", solver="lbfgs"
        ),
    }


def load_harmonized_corpus(corpus_path):
    with open(corpus_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    books = data["books"]
    texts = [b["text"] for b in books]
    labels = np.array([b["theme"] for b in books])
    return texts, labels


def _plot_test_comparison(df_test, rep_label, out_path):
    metrics = ["Accuracy", "Precision_macro", "Recall_macro", "F1_macro"]
    models = df_test["Modele"].tolist()
    x = np.arange(len(models))
    w = 0.19

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#2563eb", "#0ea5e9", "#10b981", "#f59e0b"]
    for i, m in enumerate(metrics):
        vals = df_test[m].values
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=m, color=colors[i])
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.01,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"{rep_label} — Comparaison des 5 classifieurs (Test 20%)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(cms, label_names, rep_label, out_path):
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2))
    if n == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cms.items()):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name, fontsize=10)
        ticks = np.arange(len(label_names))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(label_names, fontsize=7)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=7.5,
                )
        ax.set_ylabel("Réel", fontsize=8)
        ax.set_xlabel("Prédit", fontsize=8)

    fig.suptitle(f"{rep_label} — Matrices de confusion (Test 20%)", fontsize=12, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_cv_comparison(df_cv, rep_label, out_path):
    models = df_cv["Modele"].tolist()
    x = np.arange(len(models))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(
        x - w / 2,
        df_cv["Accuracy_moy"],
        yerr=df_cv["Accuracy_std"],
        capsize=4,
        width=w,
        label="Accuracy (moy ± std)",
        color="#2563eb",
    )
    b2 = ax.bar(
        x + w / 2,
        df_cv["F1_moy"],
        yerr=df_cv["F1_std"],
        capsize=4,
        width=w,
        label="F1-macro (moy ± std)",
        color="#10b981",
    )
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.015,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(f"{rep_label} — Validation croisée 5 plis (random_state=42)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_save(
    rep_label,
    rep_slug,
    out_dir,
    texts,
    labels,
    build_vectorizer_fn,
):
    """Évalue une représentation sur le protocole commun et sauvegarde CSV + figures."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_names = sorted(set(labels.tolist()))

    # 1. Split 80/20 stratifié (random_state=42)
    idx = np.arange(len(labels))
    tr_idx, te_idx = train_test_split(
        idx, test_size=TEST_SIZE, stratify=labels, random_state=RANDOM_STATE
    )
    X_train_txt = [texts[i] for i in tr_idx]
    X_test_txt = [texts[i] for i in te_idx]
    y_train = labels[tr_idx]
    y_test = labels[te_idx]

    vec = build_vectorizer_fn()
    X_train = vec.fit_transform(X_train_txt)
    X_test = vec.transform(X_test_txt)

    # 2. Pré-calcul des 5 plis CV (sans fuite de données)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_data = []
    for f_tr, f_va in skf.split(texts, labels):
        f_vec = build_vectorizer_fn()
        X_ftr = f_vec.fit_transform([texts[i] for i in f_tr])
        X_fva = f_vec.transform([texts[i] for i in f_va])
        fold_data.append((X_ftr, labels[f_tr], X_fva, labels[f_va]))

    classifiers = get_classifiers()
    test_rows = []
    cv_rows = []
    cms = {}

    for clf_name, clf in classifiers.items():
        # Hold-out test
        m = clone(clf)
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        cms[clf_name] = confusion_matrix(y_test, y_pred, labels=label_names)

        test_rows.append({
            "Representation": rep_label,
            "Modele": clf_name,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "Recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "F1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        })

        # 5-fold CV
        accs, precs, recs, f1s = [], [], [], []
        for X_ftr, y_ftr, X_fva, y_fva in fold_data:
            mf = clone(clf)
            mf.fit(X_ftr, y_ftr)
            yf_pred = mf.predict(X_fva)
            accs.append(accuracy_score(y_fva, yf_pred))
            precs.append(precision_score(y_fva, yf_pred, average="macro", zero_division=0))
            recs.append(recall_score(y_fva, yf_pred, average="macro", zero_division=0))
            f1s.append(f1_score(y_fva, yf_pred, average="macro", zero_division=0))

        cv_rows.append({
            "Representation": rep_label,
            "Modele": clf_name,
            "Accuracy_moy": round(float(np.mean(accs)), 4),
            "Accuracy_std": round(float(np.std(accs)), 4),
            "Precision_moy": round(float(np.mean(precs)), 4),
            "Recall_moy": round(float(np.mean(recs)), 4),
            "F1_moy": round(float(np.mean(f1s)), 4),
            "F1_std": round(float(np.std(f1s)), 4),
        })

    df_test = pd.DataFrame(test_rows)
    df_cv = pd.DataFrame(cv_rows)

    df_test.to_csv(out_dir / f"resultats_test_{rep_slug}.csv", index=False, encoding="utf-8-sig")
    df_cv.to_csv(out_dir / f"resultats_cv_{rep_slug}.csv", index=False, encoding="utf-8-sig")

    _plot_test_comparison(df_test, rep_label, out_dir / f"comparaison_classifieurs_{rep_slug}.png")
    _plot_confusion_matrices(cms, label_names, rep_label, out_dir / f"matrices_confusion_{rep_slug}.png")
    _plot_cv_comparison(df_cv, rep_label, out_dir / f"cv_classifieurs_{rep_slug}.png")

    return df_test, df_cv
