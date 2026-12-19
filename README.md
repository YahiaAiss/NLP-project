# Mini-Projet NLP (M2 HPC, USTHB 2026/2027)
## Classification thématique de livres arabes (`safahat.org`)

Ce dépôt contient la structure commune du groupe pour le mini-projet de classification thématique de livres arabes issus du site `safahat.org` (Fondation Hindawi).

### Référence scientifique
> T. Sabri, O. El Beggar, M. Kissi, *"Comparative study of Arabic text classification using feature vectorization methods"*, Procedia Computer Science 198 (2022) 269–275.

---

### Structure du dépôt

```text
NLP-project/
├── .gitignore              # Exclut les modèles (.joblib, .pkl) et fichiers temporaires
├── README.md               # Documentation du projet
├── requirements.txt        # Dépendances Python
├── common/                 # Scripts partagés (nettoyage / prétraitement, évaluation)
├── corpus/                 # Corpus par thème et par étudiant (+ corpus harmonisé)
│   ├── harmonise/
│   ├── etudiant1/
│   ├── etudiant2/
│   ├── etudiant3/
│   └── etudiant4/
├── etudiant1_bow/          # Étudiant 1 : Bag-of-Words (comptage de mots)
├── etudiant2_tfidf/        # Étudiant 2 : TF-IDF
├── etudiant3_word2vec/     # Étudiant 3 : Word2Vec
├── etudiant4_anti_oov/     # Étudiant 4 : Représentation anti-OOV pour l'arabe
├── app/                    # Application web (Streamlit / Flask)
└── resultats/              # Tableaux CSV (test & CV 5 plis) et figures PNG
```

---

### Répartition du groupe

| Étudiant | Nom & Prénom | Représentation | Dossier |
|---|---|---|---|
| Étudiant 1 | Islam Alouane | Bag-of-Words (BoW) | `etudiant1_bow/` |
| Étudiant 2 | Koudri Abderraouf | TF-IDF | `etudiant2_tfidf/` |
| Étudiant 3 | Boutemedjet Racem | Word2Vec | `etudiant3_word2vec/` |
| Étudiant 4 | Yahia Aissani | Représentation anti-OOV | `etudiant4_anti_oov/` |

---

### Installation

```bash
pip install -r requirements.txt
```

### Protocole commun d'évaluation
- **5 classifieurs** : `SVM`, `Decision Tree`, `Random Forest`, `KNN`, `Logistic Regression`
- **Validation** : découpage stratifié train/test (`random_state=42`) et validation croisée **5 plis** (`random_state=42`)
- **Note** : les modèles `.joblib` / `.pkl` ne sont pas versionnés sur GitHub (exclus via `.gitignore`) et doivent être régénérés avec les scripts d'entraînement.
