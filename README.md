# Mini-Projet NLP (M2 HPC, USTHB 2026/2027)
## Classification thématique de livres arabes (`safahat.org`)

Ce projet porte sur la **classification thématique automatique de livres arabes** collectés depuis le site [safahat.org](https://www.safahat.org) (Fondation Hindawi). Il compare **4 représentations textuelles** évaluées sur un **corpus commun harmonisé de 307 livres (8 thèmes)** avec le même prétraitement et les mêmes **5 classifieurs**.

---

### Structure des dossiers

```text
NLP-project/
├── .gitignore                              # Exclut .joblib, .pkl, __pycache__, etc.
├── README.md                               # Documentation du projet
├── requirements.txt                        # Dépendances Python
├── common/
│   ├── pretraitement.py                    # Normalisation, mots vides arabes, nettoyage et BoW
│   └── evaluation.py                       # Protocole unifié (split 80/20, CV 5 plis, métriques, figures)
├── scripts/
│   ├── harmoniser_corpus.py                # Fusionne les 4 corpus sans doublons -> corpus/harmonise/
│   └── evaluer_toutes_representations.py   # Évalue BoW, TF-IDF, Word2Vec et Anti-OOV
├── corpus/
│   ├── harmonise/corpus.json               # Corpus commun nettoyé (307 livres, 8 thèmes, sans doublons)
│   ├── etudiant1/                          # politics & science.fiction (HTML + JSON)
│   ├── etudiant2/                          # social.sciences & plays (HTML + JSON)
│   ├── etudiant3/                          # philosophy & history (HTML + JSON)
│   └── etudiant4/                          # literary.criticism & poetry (HTML + JSON + XML)
├── etudiant1_bow/                          # Étudiant 1 : Bag-of-Words
├── etudiant2_tfidf/                        # Étudiant 2 : TF-IDF
├── etudiant3_word2vec/                     # Étudiant 3 : Word2Vec (CBOW)
├── etudiant4_anti_oov/                     # Étudiant 4 : Représentation Anti-OOV (ISRI + char_wb)
├── app/
│   ├── app.py                              # Application web Flask (routes & API JSON)
│   ├── templates/                          # Pages HTML Jinja2 (Accueil, Corpus, Résultats, Classifier)
│   └── static/                             # CSS (thème éditorial) & JS (Chart.js, lightbox, filtres)
└── resultats/
    ├── etudiant1_bow/                      # CSV (test & CV) + figures PNG
    ├── etudiant2_tfidf/                    # CSV (test & CV) + figures PNG
    ├── etudiant3_word2vec/                 # CSV (test & CV) + figures PNG
    ├── etudiant4_anti_oov/                 # CSV (test & CV) + figures PNG
    └── comparaison/                        # Tableaux et figures comparatives globales
```

---

### Rôle de chaque étudiant

| Étudiant | Nom & Prénom | Thèmes collectés | Représentation textuelle | Dossier |
|---|---|---|---|---|
| Étudiant 1 | Islam Alouane | `politics`, `science.fiction` | Bag-of-Words (BoW) | `etudiant1_bow/` |
| Étudiant 2 | Koudri Abderraouf | `social.sciences`, `plays` | TF-IDF | `etudiant2_tfidf/` |
| Étudiant 3 | Boutemedjet Racem | `philosophy`, `history` | Word2Vec (CBOW) | `etudiant3_word2vec/` |
| Étudiant 4 | Yahia Aissani | `literary.criticism`, `poetry` | Anti-OOV (`ISRIStemmer` + `char_wb` 3–4) | `etudiant4_anti_oov/` |

---

### Installation

```bash
pip install -r requirements.txt
```

---

### Ordre d'exécution

1. **Collecte automatique** : exécuter les notebooks/scripts de collecte dans `etudiant1_bow/`, `etudiant2_tfidf/`, `etudiant3_word2vec/`, `etudiant4_anti_oov/downloader.ipynb` pour reconstruire les corpus bruts.
2. **Nettoyage et harmonisation du corpus** (suppression des 5 doublons et application de `common/pretraitement.py`) :
   ```bash
   python scripts/harmoniser_corpus.py
   ```
3. **Vectorisation, entraînement et évaluation comparée** (split stratifié 80/20 et validation croisée 5 plis, `random_state=42`, 5 classifieurs : `SVM`, `Decision Tree`, `Random Forest`, `KNN`, `Logistic Regression`) :
   ```bash
   python scripts/evaluer_toutes_representations.py
   ```
   *(Note : les modèles `.joblib` sont exclus du dépôt via `.gitignore` pour respecter la limite de taille GitHub ; pour les régénérer si besoin pour l'onglet « Classifier un texte », exécuter les notebooks d'entraînement correspondants.)*

---

### Lancement de l'application web (Flask)

```bash
python app/app.py
```

Puis ouvrir [http://127.0.0.1:5000](http://127.0.0.1:5000) dans le navigateur.

L'application Flask permet de :
- **Accueil (`/`)** : vue d'ensemble du corpus harmonisé, répartition `train`/`test` interactive (Chart.js), statistiques par thème et synthèse des 4 représentations.
- **Consulter le corpus (`/corpus`)** : filtres dynamiques (thème, jeu `train`/`test`, étudiant collecteur, recherche par ID) et lecteur arabe RTL avec réglage de la taille de police et du nombre de mots.
- **Résultats (`/resultats`)** : comparaison interactive Test vs Validation croisée 5 plis, heatmap F1-macro avec infobulles, onglets détaillés par représentation et galerie de figures PNG agrandissables.
- **Classifier un texte (`/classifier`)** : classification en direct sur les 8 thèmes (texte libre ou livre du jeu de test), taux OOV, scores normalisés par classe et comparaison côte à côte des 4 représentations. *(Les modèles 8 thèmes sont entraînés à la demande puis mis en cache localement dans `modeles/harmonise/`, ignoré par Git.)*

---

### Résultats principaux (corpus harmonisé, 307 livres, 8 thèmes)

| Représentation | Meilleur modèle (Test 20%) | Accuracy (Test) | F1-macro (Test) | Meilleur modèle (CV 5 plis) | Accuracy moy ± std | F1-macro moy ± std |
|---|---|---:|---:|---|---:|---:|
| **BoW** | Random Forest | 0,6774 | 0,6681 | Logistic Regression | 0,6938 ± 0,0532 | 0,6901 ± 0,0523 |
| **TF-IDF** | Logistic Regression | 0,7258 | 0,7132 | SVM | 0,7391 ± 0,0586 | 0,7309 ± 0,0609 |
| **Word2Vec** | Random Forest | 0,5968 | 0,5818 | Random Forest | 0,5437 ± 0,0613 | 0,5339 ± 0,0643 |
| **Anti-OOV** | **SVM** | **0,7581** | **0,7578** | **SVM** | **0,7492 ± 0,0352** | **0,7474 ± 0,0345** |

---

### Références

- **Article de référence** : T. Sabri, O. El Beggar, M. Kissi, *"Comparative study of Arabic text classification using feature vectorization methods"*, *Procedia Computer Science* 198 (2022) 269–275.
- **Source des données** : Site `safahat.org` — Fondation Hindawi.
