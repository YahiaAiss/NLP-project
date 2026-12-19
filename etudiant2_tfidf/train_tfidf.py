"""Mini-projet NLP (M2 HPC, USTHB 2026/2027)
Étudiant 2 (Koudri Abderraouf) : Classification thématique de livres arabes avec TF-IDF.

Protocole commun :
- Corpus partagé (par défaut : corpus/etudiant1/corpus.json, 80 livres, 2 thèmes)
  ou tout autre corpus passé via --corpus (format dict {"books": [...]} ou list [...]).
- TF-IDF implémenté à partir de zéro (IDF lissé + normalisation L2) dans common/pretraitement.py,
  strictement appris sur les données d'entraînement (aucune fuite de données),
  et vérifié numériquement contre sklearn.feature_extraction.text.TfidfVectorizer.
- 5 classifieurs : SVM, Decision Tree, Random Forest, KNN, Logistic Regression.
- Évaluation sur le jeu de test (split stratifié random_state=42) + validation croisée 5 plis.
- Sauvegarde des résultats CSV/JSON, figures PNG (resultats/) et modèles joblib (modeles/).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.pretraitement import (  # noqa: E402
    construire_tfidf,
    nettoyer,
    tfidf_vectoriser_corpus,
)

DEFAULT_CORPUS = ROOT / "corpus" / "etudiant1" / "corpus.json"
RESULTATS_DIR = ROOT / "resultats"
MODELES_DIR = ROOT / "modeles"


def charger_corpus(chemin: Path) -> list[dict]:
    """Charge un corpus JSON au format Étudiant 1 (dict) ou Étudiant 4 (list)."""
    with open(chemin, encoding="utf-8") as f:
        brut = json.load(f)

    if isinstance(brut, dict) and "books" in brut:
        livres_bruts = brut["books"]
    elif isinstance(brut, list):
        livres_bruts = brut
    else:
        raise ValueError(f"Format de corpus JSON non reconnu dans {chemin}")

    livres = []
    for b in livres_bruts:
        item = {
            "id": str(b.get("id", b.get("book_id", ""))),
            "theme": str(b.get("theme", b.get("theme_slug", ""))),
            "text": str(b.get("text", "")),
        }
        if "split" in b and b["split"] in ("train", "test"):
            item["split"] = b["split"]
        livres.append(item)
    return livres


def preparer_split(livres: list[dict], random_state: int = 42):
    """Réutilise le split existant s'il est présent, sinon split stratifié 80/20."""
    if all("split" in b for b in livres):
        train = [b for b in livres if b["split"] == "train"]
        test = [b for b in livres if b["split"] == "test"]
    else:
        themes = [b["theme"] for b in livres]
        train, test = train_test_split(
            livres, test_size=0.20, random_state=random_state, stratify=themes
        )
        for b in train:
            b["split"] = "train"
        for b in test:
            b["split"] = "test"
    return train, test


def creer_modeles(random_state: int = 42) -> dict:
    """Les 5 classifieurs du protocole commun (identiques à Étudiant 1)."""
    return {
        "SVM": LinearSVC(random_state=random_state, class_weight="balanced", max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=random_state, class_weight="balanced", n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"),
        "Logistic Regression": LogisticRegression(
            max_iter=3000, random_state=random_state, class_weight="balanced", solver="liblinear"
        ),
    }


def calculer_taux_oov(livres_eval: list[dict], vocabulaire: dict[str, int]) -> dict:
    total = 0
    inconnus = 0
    for b in livres_eval:
        for m in b["text"].split():
            total += 1
            if m not in vocabulaire:
                inconnus += 1
    taux = (100.0 * inconnus / total) if total else 0.0
    return {"total_tokens": total, "oov_tokens": inconnus, "oov_pct": taux}


def verifier_contre_sklearn(textes_train: list[str], textes_test: list[str], X_train, X_test) -> float:
    """Vérifie l'équivalence numérique entre notre TF-IDF et sklearn TfidfVectorizer."""
    vec = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"\S+",
        smooth_idf=True,
        norm="l2",
        sublinear_tf=False,
    )
    X_tr_sk = vec.fit_transform(textes_train)
    X_te_sk = vec.transform(textes_test)
    diff_tr = float(np.abs((X_train - X_tr_sk).data).max()) if (X_train - X_tr_sk).nnz else 0.0
    diff_te = float(np.abs((X_test - X_te_sk).data).max()) if (X_test - X_te_sk).nnz else 0.0
    return max(diff_tr, diff_te)


def top_termes_par_theme(X_train, y_train, vocabulaire: dict[str, int], themes: list[str], k: int = 12) -> dict:
    """Retourne les k termes au poids TF-IDF moyen le plus élevé pour chaque thème."""
    inv_vocab = {idx: mot for mot, idx in vocabulaire.items()}
    y_arr = np.array(y_train)
    top = {}
    for theme in themes:
        masque = y_arr == theme
        moyennes = np.asarray(X_train[masque].mean(axis=0)).ravel()
        indices = np.argsort(moyennes)[::-1][:k]
        top[theme] = [
            {"term": inv_vocab[int(i)], "mean_tfidf": round(float(moyennes[i]), 4)}
            for i in indices
        ]
    return top


def generer_graphiques(
    tableau_test: pd.DataFrame,
    tableau_cv: pd.DataFrame,
    modeles_entraines: dict,
    X_test,
    y_test,
    themes: list[str],
    resultats_dir: Path,
) -> None:
    """Génère les graphiques PNG pour le rapport et l'application Streamlit."""
    # 1) Comparaison sur le jeu de test
    colonnes_scores = ["Accuracy", "Precision_macro", "Recall_macro", "F1_macro"]
    ax = tableau_test.set_index("Modèle")[colonnes_scores].plot(kind="bar", figsize=(12, 6))
    ax.set_title("Comparaison des classifieurs avec la représentation TF-IDF (jeu de test)")
    ax.set_ylabel("Score")
    ax.set_xlabel("Classifieur")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Mesures")
    plt.tight_layout()
    plt.savefig(resultats_dir / "comparaison_classifieurs_tfidf.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2) Matrices de confusion
    n_modeles = len(modeles_entraines)
    fig, axes = plt.subplots(1, n_modeles, figsize=(5 * n_modeles, 4))
    if n_modeles == 1:
        axes = [axes]
    for ax, (nom, modele) in zip(axes, modeles_entraines.items()):
        preds = modele.predict(X_test)
        matrice = confusion_matrix(y_test, preds, labels=themes)
        ConfusionMatrixDisplay(confusion_matrix=matrice, display_labels=themes).plot(
            ax=ax, colorbar=False, values_format="d"
        )
        ax.set_title(nom)
        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
    plt.tight_layout()
    plt.savefig(resultats_dir / "matrices_confusion_tfidf.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3) Validation croisée 5 plis
    ordre = tableau_cv["Modèle"].tolist()
    moy = tableau_cv["F1_moy"].values
    std = tableau_cv["F1_std"].values
    plt.figure(figsize=(10, 5))
    plt.bar(ordre, moy, yerr=std, capsize=6, color="#2b6cb0")
    plt.ylim(0, 1.05)
    plt.ylabel("F1 macro (moyenne ± écart-type)")
    plt.title("Validation croisée 5 plis : TF-IDF")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(resultats_dir / "cv_classifieurs_tfidf.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4) Comparaison directe BoW vs TF-IDF si les CSV de l'Étudiant 1 sont présents
    bow_test_path = resultats_dir / "resultats_bow_etudiant1.csv"
    bow_cv_path = resultats_dir / "resultats_cv_bow_etudiant1.csv"
    if bow_test_path.exists() and bow_cv_path.exists():
        df_bow_test = pd.read_csv(bow_test_path)
        df_bow_cv = pd.read_csv(bow_cv_path)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        modeles_ordre = tableau_cv["Modèle"].tolist()
        x = np.arange(len(modeles_ordre))
        largeur = 0.36

        # Jeu de test
        bow_t_map = dict(zip(df_bow_test["Modèle"], df_bow_test["F1_macro"]))
        tfidf_t_map = dict(zip(tableau_test["Modèle"], tableau_test["F1_macro"]))
        axes[0].bar(x - largeur / 2, [bow_t_map.get(m, 0) for m in modeles_ordre], largeur, label="BoW (Étud. 1)", color="#718096")
        axes[0].bar(x + largeur / 2, [tfidf_t_map.get(m, 0) for m in modeles_ordre], largeur, label="TF-IDF (Étud. 2)", color="#2b6cb0")
        axes[0].set_title("F1 macro sur le jeu de test")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(modeles_ordre, rotation=20, ha="right")
        axes[0].set_ylabel("F1 macro")
        axes[0].set_ylim(0, 1.16)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        axes[0].legend(loc="upper center", ncol=2)

        # Validation croisée 5 plis
        bow_cv_map = dict(zip(df_bow_cv["Modèle"], zip(df_bow_cv["F1_moy"], df_bow_cv["F1_std"])))
        tfidf_cv_map = dict(zip(tableau_cv["Modèle"], zip(tableau_cv["F1_moy"], tableau_cv["F1_std"])))
        axes[1].bar(
            x - largeur / 2,
            [bow_cv_map.get(m, (0, 0))[0] for m in modeles_ordre],
            largeur,
            yerr=[bow_cv_map.get(m, (0, 0))[1] for m in modeles_ordre],
            capsize=4,
            label="BoW (Étud. 1)",
            color="#718096",
        )
        axes[1].bar(
            x + largeur / 2,
            [tfidf_cv_map.get(m, (0, 0))[0] for m in modeles_ordre],
            largeur,
            yerr=[tfidf_cv_map.get(m, (0, 0))[1] for m in modeles_ordre],
            capsize=4,
            label="TF-IDF (Étud. 2)",
            color="#2b6cb0",
        )
        axes[1].set_title("F1 macro en validation croisée (5 plis)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(modeles_ordre, rotation=20, ha="right")
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        axes[1].legend(loc="upper center", ncol=2)

        fig.suptitle("Comparaison BoW vs TF-IDF sur le même corpus et protocole", fontsize=13)
        plt.tight_layout()
        plt.savefig(resultats_dir / "comparaison_bow_vs_tfidf.png", dpi=300, bbox_inches="tight")
        plt.close()


def predire_theme(texte: str, vocabulaire: dict[str, int], idf: np.ndarray, modele) -> str:
    texte_propre = nettoyer(texte)
    vecteur = tfidf_vectoriser_corpus([texte_propre], vocabulaire, idf)
    return str(modele.predict(vecteur)[0])


def executer_pipeline(corpus_path: Path = DEFAULT_CORPUS, resultats_dir: Path = RESULTATS_DIR, modeles_dir: Path = MODELES_DIR) -> dict:
    resultats_dir.mkdir(parents=True, exist_ok=True)
    modeles_dir.mkdir(parents=True, exist_ok=True)

    livres = charger_corpus(corpus_path)
    themes = sorted({b["theme"] for b in livres})
    train, test = preparer_split(livres, random_state=42)

    print(f"Corpus : {corpus_path}")
    print(f"Total : {len(livres)} livres | Thèmes : {themes}")
    print(f"Split : {len(train)} train / {len(test)} test")

    textes_train = [b["text"] for b in train]
    textes_test = [b["text"] for b in test]
    y_train = [b["theme"] for b in train]
    y_test = [b["theme"] for b in test]

    # 1) Construction TF-IDF strictement sur le train
    vocabulaire, idf = construire_tfidf(textes_train)
    X_train = tfidf_vectoriser_corpus(textes_train, vocabulaire, idf)
    X_test = tfidf_vectoriser_corpus(textes_test, vocabulaire, idf)

    max_diff = verifier_contre_sklearn(textes_train, textes_test, X_train, X_test)
    oov = calculer_taux_oov(test, vocabulaire)
    normes_train = np.sqrt(X_train.multiply(X_train).sum(axis=1)).A1

    print(f"\nVocabulaire TF-IDF (train) : {len(vocabulaire)} mots")
    print(f"X_train : {X_train.shape} (nnz={X_train.nnz}) | X_test : {X_test.shape} (nnz={X_test.nnz})")
    print(f"Écart max vs sklearn TfidfVectorizer : {max_diff:.2e}")
    print(f"Norme L2 train (min/max) : {normes_train.min():.6f} / {normes_train.max():.6f}")
    print(f"OOV sur le test : {oov['oov_tokens']}/{oov['total_tokens']} ({oov['oov_pct']:.2f} %)")

    top_termes = top_termes_par_theme(X_train, y_train, vocabulaire, themes, k=12)

    # 2) Entraînement et évaluation des 5 classifieurs sur le jeu de test
    modeles = creer_modeles(random_state=42)
    resultats_test = []
    modeles_entraines = {}

    for nom, modele in modeles.items():
        modele.fit(X_train, y_train)
        preds = modele.predict(X_test)
        modeles_entraines[nom] = modele

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="macro", zero_division=0)
        rec = recall_score(y_test, preds, average="macro", zero_division=0)
        f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        resultats_test.append({
            "Modèle": nom,
            "Accuracy": acc,
            "Precision_macro": prec,
            "Recall_macro": rec,
            "F1_macro": f1,
        })
        print(f"\n--- {nom} (test) ---")
        print(f"Accuracy={acc:.4f} | Precision={prec:.4f} | Recall={rec:.4f} | F1_macro={f1:.4f}")
        print(classification_report(y_test, preds, zero_division=0))

    tableau_test = (
        pd.DataFrame(resultats_test)
        .sort_values(by="F1_macro", ascending=False, kind="stable")
        .reset_index(drop=True)
    )

    # 3) Validation croisée stratifiée 5 plis (vocabulaire + IDF reconstruits dans chaque pli)
    tous_textes = [b["text"] for b in livres]
    tous_labels = np.array([b["theme"] for b in livres])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    res_cv = {
        nom: {"Accuracy": [], "Precision_macro": [], "Recall_macro": [], "F1_macro": []}
        for nom in modeles
    }
    oov_plis = []

    print("\n=== Validation croisée stratifiée (5 plis) ===")
    for pli, (idx_tr, idx_te) in enumerate(skf.split(tous_textes, tous_labels), start=1):
        tr_docs = [tous_textes[i] for i in idx_tr]
        te_docs = [tous_textes[i] for i in idx_te]
        voc_f, idf_f = construire_tfidf(tr_docs)
        Xtr = tfidf_vectoriser_corpus(tr_docs, voc_f, idf_f)
        Xte = tfidf_vectoriser_corpus(te_docs, voc_f, idf_f)

        tot = sum(len(d.split()) for d in te_docs)
        inc = sum(1 for d in te_docs for m in d.split() if m not in voc_f)
        oov_pli = (100.0 * inc / tot) if tot else 0.0
        oov_plis.append(oov_pli)

        for nom, modele in modeles.items():
            m = clone(modele).fit(Xtr, tous_labels[idx_tr])
            p = m.predict(Xte)
            res_cv[nom]["Accuracy"].append(accuracy_score(tous_labels[idx_te], p))
            res_cv[nom]["Precision_macro"].append(
                precision_score(tous_labels[idx_te], p, average="macro", zero_division=0)
            )
            res_cv[nom]["Recall_macro"].append(
                recall_score(tous_labels[idx_te], p, average="macro", zero_division=0)
            )
            res_cv[nom]["F1_macro"].append(
                f1_score(tous_labels[idx_te], p, average="macro", zero_division=0)
            )

        print(f"Pli {pli}/5 terminé | vocabulaire={len(voc_f)} | OOV={oov_pli:.2f} %")

    lignes_cv = []
    for nom, r in res_cv.items():
        lignes_cv.append({
            "Modèle": nom,
            "Accuracy_moy": float(np.mean(r["Accuracy"])),
            "Accuracy_std": float(np.std(r["Accuracy"])),
            "Precision_moy": float(np.mean(r["Precision_macro"])),
            "Recall_moy": float(np.mean(r["Recall_macro"])),
            "F1_moy": float(np.mean(r["F1_macro"])),
            "F1_std": float(np.std(r["F1_macro"])),
        })
    tableau_cv = (
        pd.DataFrame(lignes_cv)
        .sort_values(by="F1_moy", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    meilleur_cv = str(tableau_cv.iloc[0]["Modèle"])

    # 4) Sauvegarde des CSV
    tableau_test.to_csv(resultats_dir / "resultats_tfidf_etudiant2.csv", index=False, encoding="utf-8-sig")
    tableau_cv.to_csv(resultats_dir / "resultats_cv_tfidf_etudiant2.csv", index=False, encoding="utf-8-sig")

    noms_fr = {
        "SVM": "SVM",
        "Decision Tree": "Arbre de décision",
        "Random Forest": "Forêt aléatoire",
        "KNN": "KNN",
        "Logistic Regression": "Régression logistique",
    }
    resume_csv = pd.DataFrame([
        {
            "Représentation": "TF-IDF",
            "Classifieur": noms_fr.get(row["Modèle"], row["Modèle"]),
            "Accuracy": row["Accuracy"],
            "F1 (macro)": row["F1_macro"],
        }
        for _, row in tableau_test.iterrows()
    ])
    resume_csv.to_csv(resultats_dir / "resultats_tfidf.csv", index=False, encoding="utf-8-sig")

    # 5) Sauvegarde du JSON structuré (compatible format groupe)
    resume_json = {
        "student": "etudiant2",
        "author": "Koudri Abderraouf",
        "representation": "TF-IDF",
        "corpus": str(corpus_path.relative_to(ROOT)).replace("\\", "/") if corpus_path.is_relative_to(ROOT) else str(corpus_path),
        "n_books": len(livres),
        "n_train": len(train),
        "n_test": len(test),
        "label_names": themes,
        "feature_dim": len(vocabulaire),
        "max_diff_vs_sklearn": max_diff,
        "oov_stats_test": {
            "vocab_size": len(vocabulaire),
            "token_oov_rate": round(oov["oov_pct"] / 100.0, 4),
            "coverage_rate": round(1.0 - oov["oov_pct"] / 100.0, 4),
            "total_tokens": oov["total_tokens"],
            "oov_tokens": oov["oov_tokens"],
        },
        "mean_cv_oov_pct": round(float(np.mean(oov_plis)), 2),
        "best_model_cv": meilleur_cv,
        "top_terms_per_theme": top_termes,
        "results": [
            {
                "representation": "TF-IDF",
                "classifier": row["Modèle"],
                "accuracy": round(float(row["Accuracy"]), 4),
                "precision_macro": round(float(row["Precision_macro"]), 4),
                "recall_macro": round(float(row["Recall_macro"]), 4),
                "f1_macro": round(float(row["F1_macro"]), 4),
            }
            for _, row in tableau_test.iterrows()
        ],
        "cv_results": [
            {
                "representation": "TF-IDF",
                "classifier": row["Modèle"],
                "accuracy_mean": round(float(row["Accuracy_moy"]), 4),
                "accuracy_std": round(float(row["Accuracy_std"]), 4),
                "precision_mean": round(float(row["Precision_moy"]), 4),
                "recall_mean": round(float(row["Recall_moy"]), 4),
                "f1_mean": round(float(row["F1_moy"]), 4),
                "f1_std": round(float(row["F1_std"]), 4),
            }
            for _, row in tableau_cv.iterrows()
        ],
    }
    with open(resultats_dir / "etudiant2_tfidf_results.json", "w", encoding="utf-8") as f:
        json.dump(resume_json, f, indent=2, ensure_ascii=False)

    # 6) Génération des graphiques
    generer_graphiques(tableau_test, tableau_cv, modeles_entraines, X_test, y_test, themes, resultats_dir)

    # 7) Sauvegarde des modèles joblib (exclus de Git par .gitignore)
    joblib.dump(vocabulaire, modeles_dir / "vocabulaire_tfidf_etudiant2.joblib")
    joblib.dump(idf, modeles_dir / "idf_tfidf_etudiant2.joblib")
    joblib.dump(modeles_entraines, modeles_dir / "modeles_tfidf_etudiant2.joblib")

    # 8) Vérification des prédictions de bout en bout sur le jeu de test
    corrects = sum(
        predire_theme(b["text"], vocabulaire, idf, modeles_entraines[meilleur_cv]) == b["theme"]
        for b in test
    )
    print(f"\n=== Résumé final ===")
    print("Tableau test :\n", tableau_test.to_string(index=False))
    print("\nTableau CV (5 plis) :\n", tableau_cv.to_string(index=False))
    print(f"\nMeilleur modèle (CV F1 macro) : {meilleur_cv}")
    print(f"Vérification prédiction bout-en-bout : {corrects}/{len(test)} livres test corrects")
    print(f"Fichiers enregistrés dans {resultats_dir} et {modeles_dir}")
    return resume_json


def main():
    parser = argparse.ArgumentParser(description="Entraînement et évaluation TF-IDF (Étudiant 2)")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Chemin vers corpus.json")
    args = parser.parse_args()
    executer_pipeline(corpus_path=args.corpus)


if __name__ == "__main__":
    main()
