import sys
import json
import html
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.pretraitement import nettoyer, bow_vectoriser_corpus

# ---------------------------------------------------------------
# CONFIGURATION : une entrée par représentation.
# Pour ajouter TF-IDF, Word2Vec... il suffira d'ajouter un bloc ici.
# ---------------------------------------------------------------
CORPUS = ROOT / "corpus" / "harmonise" / "corpus.json"
COMPARAISON_IMAGES = {
    "Comparaison F1-macro (Test 20%)": ROOT / "resultats" / "comparaison" / "comparaison_representations_test.png",
    "Comparaison F1-macro (CV 5 plis)": ROOT / "resultats" / "comparaison" / "comparaison_representations_cv.png",
    "Heatmap F1-macro (CV 5 plis)": ROOT / "resultats" / "comparaison" / "heatmap_f1_representations.png",
}
REPRESENTATIONS = {
    "BoW": {
        "test": ROOT / "resultats" / "etudiant1_bow" / "resultats_test_bow.csv",
        "cv": ROOT / "resultats" / "etudiant1_bow" / "resultats_cv_bow.csv",
        "images": {
            "Comparaison (test)": ROOT / "resultats" / "etudiant1_bow" / "comparaison_classifieurs_bow.png",
            "Matrices de confusion": ROOT / "resultats" / "etudiant1_bow" / "matrices_confusion_bow.png",
            "Validation croisée": ROOT / "resultats" / "etudiant1_bow" / "cv_classifieurs_bow.png",
        },
        "vocabulaire": ROOT / "modeles" / "vocabulaire_bow_etudiant1.joblib",
        "modeles": ROOT / "modeles" / "modeles_bow_etudiant1.joblib",
    },
    "TF-IDF": {
        "test": ROOT / "resultats" / "etudiant2_tfidf" / "resultats_test_tfidf.csv",
        "cv": ROOT / "resultats" / "etudiant2_tfidf" / "resultats_cv_tfidf.csv",
        "images": {
            "Comparaison (test)": ROOT / "resultats" / "etudiant2_tfidf" / "comparaison_classifieurs_tfidf.png",
            "Matrices de confusion": ROOT / "resultats" / "etudiant2_tfidf" / "matrices_confusion_tfidf.png",
            "Validation croisée": ROOT / "resultats" / "etudiant2_tfidf" / "cv_classifieurs_tfidf.png",
        },
        "vocabulaire": ROOT / "modeles" / "vocabulaire_tfidf_etudiant2.joblib",
        "modeles": ROOT / "modeles" / "modeles_tfidf_etudiant2.joblib",
    },
    "Word2Vec": {
        "test": ROOT / "resultats" / "etudiant3_word2vec" / "resultats_test_word2vec.csv",
        "cv": ROOT / "resultats" / "etudiant3_word2vec" / "resultats_cv_word2vec.csv",
        "images": {
            "Comparaison (test)": ROOT / "resultats" / "etudiant3_word2vec" / "comparaison_classifieurs_word2vec.png",
            "Matrices de confusion": ROOT / "resultats" / "etudiant3_word2vec" / "matrices_confusion_word2vec.png",
            "Validation croisée": ROOT / "resultats" / "etudiant3_word2vec" / "cv_classifieurs_word2vec.png",
        },
        "vocabulaire": ROOT / "modeles" / "vocabulaire_word2vec_etudiant3.joblib",
        "modeles": ROOT / "modeles" / "modeles_word2vec_etudiant3.joblib",
    },
    "Anti-OOV": {
        "test": ROOT / "resultats" / "etudiant4_anti_oov" / "resultats_test_anti_oov.csv",
        "cv": ROOT / "resultats" / "etudiant4_anti_oov" / "resultats_cv_anti_oov.csv",
        "images": {
            "Comparaison (test)": ROOT / "resultats" / "etudiant4_anti_oov" / "comparaison_classifieurs_anti_oov.png",
            "Matrices de confusion": ROOT / "resultats" / "etudiant4_anti_oov" / "matrices_confusion_anti_oov.png",
            "Validation croisée": ROOT / "resultats" / "etudiant4_anti_oov" / "cv_classifieurs_anti_oov.png",
        },
        "vocabulaire": ROOT / "modeles" / "vocabulaire_anti_oov_etudiant4.joblib",
        "modeles": ROOT / "modeles" / "modeles_anti_oov_etudiant4.joblib",
    },
}

st.set_page_config(page_title="Classification de livres arabes", layout="wide")


# ---------------------------------------------------------------
# Chargement des fichiers (mis en cache : lus une seule fois)
# ---------------------------------------------------------------
@st.cache_data
def charger_corpus():
    with open(CORPUS, encoding="utf-8") as f:
        livres = json.load(f)["books"]
    for b in livres:
        b["nb_mots"] = len(b["text"].split())
    return livres


@st.cache_data
def charger_csv(chemin):
    df = pd.read_csv(chemin)
    df = df.rename(columns={"Modèle": "Modele"})
    return df


@st.cache_resource
def charger_joblib(chemin):
    return joblib.load(chemin)


def afficher_arabe(texte):
    """Affiche du texte arabe de droite à gauche."""
    st.markdown(
        f'<div dir="rtl" style="font-size:20px; line-height:2; text-align:right;">'
        f"{html.escape(texte)}</div>",
        unsafe_allow_html=True,
    )


if not CORPUS.exists():
    st.error(f"Fichier introuvable : {CORPUS}")
    st.stop()

livres = charger_corpus()
df_livres = pd.DataFrame(
    [{"id": b["id"], "theme": b["theme"], "collected_by": b.get("collected_by", ""), "split": b.get("split", ""), "nb_mots": b["nb_mots"]}
     for b in livres]
)

# ---------------------------------------------------------------
# Menu
# ---------------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Page",
    ["Accueil", "Consulter le corpus", "Résultats"],
)

# ---------------------------------------------------------------
# PAGE 1 : Accueil
# ---------------------------------------------------------------
if page == "Accueil":
    st.title("Classification thématique de livres arabes")
    st.write("Corpus construit à partir de la Fondation Hindawi (safahat.org). "
             "Cette application permet de consulter le corpus et de visualiser "
             "les résultats des différentes représentations de texte.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Livres", len(df_livres))
    c2.metric("Thèmes", df_livres["theme"].nunique())
    c3.metric("Livres en train", int((df_livres["split"] == "train").sum()))
    c4.metric("Livres en test", int((df_livres["split"] == "test").sum()))

    st.subheader("Statistiques par thème")
    stats = df_livres.groupby("theme")["nb_mots"].agg(
        nb_livres="count", mots_total="sum", mots_moyenne="mean", mots_min="min", mots_max="max"
    ).round(0).astype(int)
    st.dataframe(stats)

    st.subheader("Nombre de livres par thème et par jeu")
    repartition = df_livres.groupby(["theme", "split"]).size().unstack(fill_value=0)
    st.bar_chart(repartition)

# ---------------------------------------------------------------
# PAGE 2 : Consulter le corpus
# ---------------------------------------------------------------
elif page == "Consulter le corpus":
    st.title("Consulter le corpus")

    col1, col2, col3 = st.columns(3)
    themes = ["Tous"] + sorted(df_livres["theme"].unique())
    theme_choisi = col1.selectbox("Thème", themes)
    jeu_choisi = col2.selectbox("Jeu", ["Tous", "train", "test"])
    etudiants = ["Tous"] + sorted(e for e in df_livres["collected_by"].unique() if e)
    etudiant_choisi = col3.selectbox("Collecté par", etudiants)

    filtre = df_livres
    if theme_choisi != "Tous":
        filtre = filtre[filtre["theme"] == theme_choisi]
    if jeu_choisi != "Tous":
        filtre = filtre[filtre["split"] == jeu_choisi]
    if etudiant_choisi != "Tous":
        filtre = filtre[filtre["collected_by"] == etudiant_choisi]

    st.write(f"{len(filtre)} livre(s)")
    st.dataframe(filtre, hide_index=True)

    if len(filtre) > 0:
        id_choisi = st.selectbox("Ouvrir un livre", filtre["id"].tolist())
        livre = next(b for b in livres if b["id"] == id_choisi)
        st.write(f"**Thème :** {livre['theme']}  |  **Jeu :** {livre.get('split', '')}  |  "
                 f"**Mots (texte nettoyé) :** {livre['nb_mots']}")
        nb_extrait = st.slider("Nombre de mots à afficher", 50, 1000, 300, step=50)
        afficher_arabe(" ".join(livre["text"].split()[:nb_extrait]))

# ---------------------------------------------------------------
# PAGE 3 : Résultats
# ---------------------------------------------------------------
elif page == "Résultats":
    st.title("Résultats des classifieurs")

    disponibles = {nom: cfg for nom, cfg in REPRESENTATIONS.items()
                   if cfg["test"].exists() or cfg["cv"].exists()}
    if not disponibles:
        st.warning("Aucun fichier de résultats trouvé dans le dossier resultats/.")
        st.stop()

    # --- comparaison entre représentations (F1 macro) ---
    st.subheader("Comparaison des représentations")
    type_eval = st.radio("Évaluation", ["Jeu de test", "Validation croisée (5 plis)"], horizontal=True)
    cle = "test" if type_eval == "Jeu de test" else "cv"
    colonne_f1 = "F1_macro" if cle == "test" else "F1_moy"

    morceaux = []
    for nom, cfg in disponibles.items():
        if cfg[cle].exists():
            d = charger_csv(cfg[cle])
            d["Representation"] = nom
            morceaux.append(d)
    if morceaux:
        tout = pd.concat(morceaux, ignore_index=True)
        pivot = tout.pivot(index="Modele", columns="Representation", values=colonne_f1)
        st.bar_chart(pivot)
        st.dataframe(pivot.style.format("{:.4f}"))
    else:
        st.info("Pas de fichier pour ce type d'évaluation.")

    comp_dispo = [(titre, ch) for titre, ch in COMPARAISON_IMAGES.items() if ch.exists()]
    if comp_dispo:
        with st.expander("Graphiques de comparaison globale", expanded=True):
            for titre, ch in comp_dispo:
                st.image(str(ch), caption=titre)

    # --- détail d'une représentation ---
    st.subheader("Détail par représentation")
    nom_rep = st.selectbox("Représentation", list(disponibles.keys()))
    cfg = disponibles[nom_rep]

    onglets = st.tabs(["Test", "Validation croisée", "Graphiques"])
    with onglets[0]:
        if cfg["test"].exists():
            st.dataframe(charger_csv(cfg["test"]).style.format(precision=4),
                         hide_index=True)
        else:
            st.info("Fichier de test absent.")
    with onglets[1]:
        if cfg["cv"].exists():
            st.dataframe(charger_csv(cfg["cv"]).style.format(precision=4),
                         hide_index=True)
        else:
            st.info("Fichier de validation croisée absent.")
    with onglets[2]:
        trouve = False
        for titre, chemin in cfg["images"].items():
            if chemin.exists():
                st.image(str(chemin), caption=titre)
                trouve = True
        if not trouve:
            st.info("Aucune image trouvée.")    