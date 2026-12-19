"""Nettoyage et vectorisation partagés (mêmes fonctions que dans les notebooks)."""
import re
import numpy as np
import nltk
from scipy.sparse import csr_matrix
from nltk.corpus import stopwords

try:
    stopwords.words("arabic")
except LookupError:
    nltk.download("stopwords", quiet=True)


def normaliser(texte):
    texte = re.sub(r"[\u0623\u0625\u0622]", "\u0627", texte)  # أ إ آ -> ا
    texte = re.sub(r"\u0649", "\u064A", texte)                # ى -> ي
    texte = re.sub(r"\u0629", "\u0647", texte)                # ة -> ه
    return texte


mots_vides = {normaliser(m) for m in stopwords.words("arabic")}

mots_vides_en_plus = """
كانت يكون تكون يكن تكن وكان كانوا وكانت فكان كنت كنا يزال تزال ظل ظلت
يمكن يمكننا ويمكن يجب ينبغي يستطيع نستطيع تستطيع تم يتم
وفي ففي فقد وقد لقد ولقد بان بانه بانها لان لانه لانها لكنه لكنها ولكنه ولكنها
انها انهم اننا انني انك وانه وانما فانه فانها فحسب
عندما وعندما عندئذ وعندئذ خلال ضد حول بينما بسبب بحيث اثناء وراء داخل خارج عبر
طوال رغم ورغم سواء مقابل ضمن
عنه عنها عليها عليهم علينا اليه اليها اليهم معه معها منهم منهما بينهما بينها بينهم
لديه لدينا
لذلك ولذلك بذلك وبذلك وذلك وهذا وهذه وهكذا وهناك وهنا بهذا بهذه لهذا ولهذا لهذه
وكذلك وكما مثلما
وهي وهم ونحن وانا فهو فهي ومع وبين وبعد ولما فلما فما فلم فلن فليس وليس وليست
فقط والتي وغير وغيرها واما وربما ولعل وخاصه وحتي وكل وعن وبالتالي ولم
نفسه نفسها ذاته ذاتها كله كلها جميعا معا وحده وحدها بعضها انفسهم الجميع
اخري اخر
تماما دائما جدا مثلا احيانا فعلا خصوصا تقريبا بالفعل بالطبع اساسا انذاك
قال وقال فقال قائلا
بد الخ وي
""".split()

mots_vides |= {normaliser(m) for m in mots_vides_en_plus}


def nettoyer(texte):
    texte = re.sub(r"لديك حساب\s*؟?\s*تسجيل دخول", " ", texte)
    texte = re.sub(r"«مؤسسة هنداوي».*?العربية\.", " ", texte)
    texte = re.sub(r"جميع الحقوق محفوظة لمؤسسة هنداوي ©\s*\S+", " ", texte)
    texte = re.sub(r"[\u064B-\u0652\u0670]", "", texte)
    texte = re.sub(r"\u0640", "", texte)
    texte = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", " ", texte)
    texte = normaliser(texte)
    texte = re.sub(r"[^\u0621-\u063A\u0641-\u064A\s]", " ", texte)
    texte = re.sub(r"\s+", " ", texte).strip()
    mots = [m for m in texte.split() if m not in mots_vides]
    return " ".join(mots)


def bow_vectoriser_corpus(corpus, vocabulaire):
    lignes, colonnes, valeurs = [], [], []
    for i, doc in enumerate(corpus):
        compteurs = {}
        for m in doc.split():
            if m in vocabulaire:
                j = vocabulaire[m]
                compteurs[j] = compteurs.get(j, 0) + 1
        for j, compte in compteurs.items():
            lignes.append(i)
            colonnes.append(j)
            valeurs.append(compte)
    return csr_matrix((valeurs, (lignes, colonnes)),
                      shape=(len(corpus), len(vocabulaire)), dtype=np.int32)


def construire_tfidf(corpus_train):
    """Construit le vocabulaire et le vecteur IDF lissé sur le corpus d'entraînement uniquement.

    Formule IDF lissée (équivalente à sklearn TfidfVectorizer(smooth_idf=True)) :
        idf(t) = log((1 + N) / (1 + df(t))) + 1
    """
    n_docs = len(corpus_train)
    df = {}
    for doc in corpus_train:
        for mot in set(doc.split()):
            df[mot] = df.get(mot, 0) + 1

    vocabulaire = {mot: i for i, mot in enumerate(sorted(df))}
    idf = np.empty(len(vocabulaire), dtype=np.float64)
    for mot, idx in vocabulaire.items():
        idf[idx] = np.log((1.0 + n_docs) / (1.0 + df[mot])) + 1.0
    return vocabulaire, idf


def tfidf_vectoriser_corpus(corpus, vocabulaire, idf):
    """Vectorise un corpus en matrice creuse TF-IDF normalisée L2.

    TF = nombre d'occurrences du mot dans le document
    TF-IDF(d, t) = TF(d, t) * idf(t)
    Normalisation L2 ligne par ligne (comme sklearn TfidfVectorizer(norm='l2')).
    """
    lignes, colonnes, valeurs = [], [], []
    for i, doc in enumerate(corpus):
        compteurs = {}
        for m in doc.split():
            j = vocabulaire.get(m)
            if j is not None:
                compteurs[j] = compteurs.get(j, 0) + 1
        if not compteurs:
            continue
        poids = {j: c * idf[j] for j, c in compteurs.items()}
        norme = float(np.sqrt(sum(v * v for v in poids.values())))
        if norme > 0.0:
            for j, v in poids.items():
                lignes.append(i)
                colonnes.append(j)
                valeurs.append(v / norme)
    return csr_matrix((valeurs, (lignes, colonnes)),
                      shape=(len(corpus), len(vocabulaire)), dtype=np.float64)