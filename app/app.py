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
CORPUS = ROOT / "corpus" / "etudiant1" / "corpus.json"
REPRESENTATIONS = {
    "BoW": {
        "test": ROOT / "resultats" / "resultats_bow_etudiant1.csv",
        "cv": ROOT / "resultats" / "resultats_cv_bow_etudiant1.csv",
        "images": {
            "Comparaison (test)": ROOT / "resultats" / "comparaison_classifieurs_bow.png",
            "Matrices de confusion": ROOT / "resultats" / "matrices_confusion_bow.png",
            "Validation croisée": ROOT / "resultats" / "cv_classifieurs_bow.png",
        },
        "vocabulaire": ROOT / "modeles" / "vocabulaire_bow_etudiant1.joblib",
        "modeles": ROOT / "modeles" / "modeles_bow_etudiant1.joblib",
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
    [{"id": b["id"], "theme": b["theme"], "split": b.get("split", ""), "nb_mots": b["nb_mots"]}
     for b in livres]
)

# ---------------------------------------------------------------
# Menu
# ---------------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Page",
    ["Accueil", "Consulter le corpus", "Résultats", "Classifier un texte"],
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

    col1, col2 = st.columns(2)
    themes = ["Tous"] + sorted(df_livres["theme"].unique())
    theme_choisi = col1.selectbox("Thème", themes)
    jeu_choisi = col2.selectbox("Jeu", ["Tous", "train", "test"])

    filtre = df_livres
    if theme_choisi != "Tous":
        filtre = filtre[filtre["theme"] == theme_choisi]
    if jeu_choisi != "Tous":
        filtre = filtre[filtre["split"] == jeu_choisi]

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

# ---------------------------------------------------------------
# PAGE 4 : Classifier un texte
# ---------------------------------------------------------------
else:
    st.title("Classifier un texte")

    dispo = {nom: cfg for nom, cfg in REPRESENTATIONS.items()
             if cfg["vocabulaire"].exists() and cfg["modeles"].exists()}
    if not dispo:
        st.warning("Aucun modèle sauvegardé trouvé dans le dossier modeles/.")
        st.stop()

    c1, c2 = st.columns(2)
    nom_rep = c1.selectbox("Représentation", list(dispo.keys()))
    vocabulaire = charger_joblib(dispo[nom_rep]["vocabulaire"])
    modeles = charger_joblib(dispo[nom_rep]["modeles"])
    nom_modele = c2.selectbox("Classifieur", list(modeles.keys()))

    livres_test = [b for b in livres if b.get("split") == "test"]
    options = ["(saisie libre)"] + [f"{b['id']} ({b['theme']})" for b in livres_test]
    choix = st.selectbox("Exemple : prendre un livre du jeu de test", options)

    texte_initial = ""
    if choix != "(saisie libre)":
        id_choisi = choix.split(" ")[0]
        livre = next(b for b in livres_test if b["id"] == id_choisi)
        texte_initial = " ".join(livre["text"].split()[:2000])

    texte = st.text_area("Texte arabe à classifier", value=texte_initial, height=250,
                         key=f"texte_{choix}")

    if st.button("Classifier"):
        if not texte.strip():
            st.warning("Écris ou colle d'abord un texte.")
        else:
            propre = nettoyer(texte)
            mots = propre.split()
            if not mots:
                st.warning("Après nettoyage, il ne reste aucun mot.")
            else:
                inconnus = sum(1 for m in mots if m not in vocabulaire)
                vecteur = bow_vectoriser_corpus([propre], vocabulaire)
                prediction = modeles[nom_modele].predict(vecteur)[0]

                st.success(f"Thème prédit : **{prediction}**")
                st.write(f"Mots après nettoyage : {len(mots)}  |  "
                         f"hors vocabulaire : {inconnus} ({100 * inconnus / len(mots):.1f} %)")
                if choix != "(saisie libre)":
                    st.write(f"Thème réel : **{livre['theme']}**")