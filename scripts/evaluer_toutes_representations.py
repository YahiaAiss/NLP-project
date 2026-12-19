"""Évalue les 4 représentations sur le corpus harmonisé avec le protocole unifié.

Chaque étudiant a son propre dossier dans resultats/ :
- resultats/etudiant1_bow/
- resultats/etudiant2_tfidf/
- resultats/etudiant3_word2vec/
- resultats/etudiant4_anti_oov/
Et la comparaison globale est enregistrée dans :
- resultats/comparaison/
"""

import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.stem.isri import ISRIStemmer
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.evaluation import evaluate_and_save, load_harmonized_corpus
from common.pretraitement import bow_vectoriser_corpus


class BoWVectorizer:
    """Représentation 1 (Étudiant 1) : Bag-of-Words."""

    def __init__(self):
        self.vocab = {}

    def fit_transform(self, texts):
        freq = {}
        for doc in texts:
            for m in doc.split():
                freq[m] = freq.get(m, 0) + 1
        self.vocab = {m: i for i, m in enumerate(sorted(freq))}
        return bow_vectoriser_corpus(texts, self.vocab)

    def transform(self, texts):
        return bow_vectoriser_corpus(texts, self.vocab)


class TfidfCustomVectorizer:
    """Représentation 2 (Étudiant 2) : TF-IDF avec normalisation L2."""

    def __init__(self):
        self.vocab = {}
        self.idf = {}

    def fit_transform(self, texts):
        freq = {}
        for doc in texts:
            for m in doc.split():
                freq[m] = freq.get(m, 0) + 1
        self.vocab = {m: i for i, m in enumerate(sorted(freq))}

        n_docs = len(texts)
        nt_count = {}
        for doc in texts:
            for mot in set(doc.split()):
                if mot in self.vocab:
                    nt_count[mot] = nt_count.get(mot, 0) + 1
        self.idf = {
            mot: math.log(n_docs / (nt_count.get(mot, 0) + 1))
            for mot in self.vocab
        }
        return self.transform(texts)

    def transform(self, texts):
        rows, cols, vals = [], [], []
        for i, doc in enumerate(texts):
            tokens = doc.split()
            nd = len(tokens)
            if nd == 0:
                continue
            counts = Counter(tokens)
            for mot, c in counts.items():
                if mot in self.vocab:
                    rows.append(i)
                    cols.append(self.vocab[mot])
                    vals.append((c / nd) * self.idf[mot])
        mat = csr_matrix((vals, (rows, cols)), shape=(len(texts), len(self.vocab)))
        return normalize(mat, norm="l2")


class Word2VecVectorizer:
    """Représentation 3 (Étudiant 3) : Word2Vec CBOW (D=100, window=2, min_count=5, epochs=5)."""

    def __init__(self):
        self.model = None
        self.dim = 100

    def _docs_to_mat(self, texts):
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        wv = self.model.wv
        for i, doc in enumerate(texts):
            vecs = [wv[w] for w in doc.split() if w in wv]
            if vecs:
                mat[i] = np.mean(vecs, axis=0)
        return mat

    def fit_transform(self, texts):
        sentences = [doc.split() for doc in texts]
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.dim,
            window=2,
            min_count=5,
            sg=0,
            epochs=5,
            seed=42,
            workers=1,
        )
        return self._docs_to_mat(texts)

    def transform(self, texts):
        return self._docs_to_mat(texts)


def _ws_split(txt):
    return txt.split()


_STEM_CACHE = {}
_STEMMER = ISRIStemmer()


def _stem_word(w):
    res = _STEM_CACHE.get(w)
    if res is None:
        res = _STEMMER.stem(w)
        _STEM_CACHE[w] = res
    return res


class AntiOOVVectorizer:
    """Représentation 4 (Étudiant 4) : ArMorph-Subword (racines ISRI + sous-mots char_wb 3-4)."""

    def __init__(self, max_stem_features=8000, stem_weight=0.55, char_weight=0.45):
        self.stem_weight = stem_weight
        self.char_weight = char_weight
        self.stem_vec = TfidfVectorizer(
            tokenizer=_ws_split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_features=max_stem_features,
            sublinear_tf=True,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            min_df=2,
            sublinear_tf=True,
        )

    def _stem_docs(self, texts):
        return [" ".join(_stem_word(t) for t in doc.split()) for doc in texts]

    def fit_transform(self, texts):
        stem_docs = self._stem_docs(texts)
        x_stem = self.stem_vec.fit_transform(stem_docs)
        x_char = self.char_vec.fit_transform(texts)
        return normalize(
            hstack([x_stem * self.stem_weight, x_char * self.char_weight]).tocsr(),
            norm="l2",
        )

    def transform(self, texts):
        stem_docs = self._stem_docs(texts)
        x_stem = self.stem_vec.transform(stem_docs)
        x_char = self.char_vec.transform(texts)
        return normalize(
            hstack([x_stem * self.stem_weight, x_char * self.char_weight]).tocsr(),
            norm="l2",
        )


def plot_global_comparison(df_test_all, df_cv_all, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reps = df_test_all["Representation"].unique().tolist()
    models = df_test_all["Modele"].unique().tolist()
    colors = ["#2563eb", "#0ea5e9", "#f59e0b", "#10b981"]

    # 1. Comparaison F1-macro Test
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(models))
    w = 0.19
    for i, rep in enumerate(reps):
        sub = df_test_all[df_test_all["Representation"] == rep].set_index("Modele").loc[models]
        bars = ax.bar(x + (i - 1.5) * w, sub["F1_macro"], width=w, label=rep, color=colors[i])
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
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1-macro")
    ax.set_title("Comparaison des 4 représentations — F1-macro (Test 20%, corpus harmonisé)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "comparaison_representations_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Comparaison F1-macro CV 5 plis
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, rep in enumerate(reps):
        sub = df_cv_all[df_cv_all["Representation"] == rep].set_index("Modele").loc[models]
        bars = ax.bar(
            x + (i - 1.5) * w,
            sub["F1_moy"],
            yerr=sub["F1_std"],
            capsize=3,
            width=w,
            label=rep,
            color=colors[i],
        )
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.015,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("F1-macro (moyenne ± std)")
    ax.set_title("Comparaison des 4 représentations — Validation croisée 5 plis")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "comparaison_representations_cv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Heatmap F1-macro CV
    piv = df_cv_all.pivot(index="Representation", columns="Modele", values="F1_moy").loc[reps, models]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    im = ax.imshow(piv.values, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(models)))
    ax.set_yticks(np.arange(len(reps)))
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_yticklabels(reps)
    for i in range(len(reps)):
        for j in range(len(models)):
            val = piv.values[i, j]
            ax.text(
                j,
                i,
                f"{val:.4f}",
                ha="center",
                va="center",
                color="white" if val > 0.55 else "black",
                fontsize=9,
            )
    ax.set_title("Heatmap F1-macro (CV 5 plis) — Représentations × Classifieurs")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_dir / "heatmap_f1_representations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    corpus_path = ROOT / "corpus" / "harmonise" / "corpus.json"
    texts, labels = load_harmonized_corpus(corpus_path)

    configs = [
        ("BoW", "bow", "etudiant1_bow", BoWVectorizer),
        ("TF-IDF", "tfidf", "etudiant2_tfidf", TfidfCustomVectorizer),
        ("Word2Vec", "word2vec", "etudiant3_word2vec", Word2VecVectorizer),
        ("Anti-OOV", "anti_oov", "etudiant4_anti_oov", AntiOOVVectorizer),
    ]

    all_test = []
    all_cv = []
    for rep_label, rep_slug, folder, builder in configs:
        print(f"\n=== Évaluation : {rep_label} -> resultats/{folder}/ ===")
        df_t, df_c = evaluate_and_save(
            rep_label=rep_label,
            rep_slug=rep_slug,
            out_dir=ROOT / "resultats" / folder,
            texts=texts,
            labels=labels,
            build_vectorizer_fn=builder,
        )
        all_test.append(df_t)
        all_cv.append(df_c)
        print(df_t.to_string(index=False))

    comp_dir = ROOT / "resultats" / "comparaison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    df_test_all = pd.concat(all_test, ignore_index=True)
    df_cv_all = pd.concat(all_cv, ignore_index=True)
    df_test_all.to_csv(comp_dir / "comparison_test.csv", index=False, encoding="utf-8-sig")
    df_cv_all.to_csv(comp_dir / "comparison_cv.csv", index=False, encoding="utf-8-sig")
    plot_global_comparison(df_test_all, df_cv_all, comp_dir)
    print(f"\nComparaison globale enregistrée dans : {comp_dir}")


if __name__ == "__main__":
    main()
