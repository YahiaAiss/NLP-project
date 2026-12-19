"""Fusionne les corpus des 4 étudiants en un corpus commun harmonisé sans doublons."""

import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.pretraitement import nettoyer


def harmoniser():
    livres = []
    vus = set()
    doublons = []

    for i in range(1, 5):
        chemin = ROOT / "corpus" / f"etudiant{i}" / "corpus.json"
        with open(chemin, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data["books"] if isinstance(data, dict) and "books" in data else data

        for b in items:
            bid = str(b.get("id") or b.get("book_id"))
            theme = b.get("theme") or b.get("theme_slug")
            texte_brut = b.get("text", "")

            if bid in vus:
                doublons.append((bid, f"etudiant{i}", theme))
                continue

            texte_propre = nettoyer(texte_brut)
            if len(texte_propre.split()) < 20:
                continue

            vus.add(bid)
            livres.append({
                "id": bid,
                "theme": theme,
                "collected_by": f"etudiant{i}",
                "text": texte_propre,
            })

    labels = [b["theme"] for b in livres]
    idx = list(range(len(livres)))
    tr_idx, te_idx = train_test_split(
        idx, test_size=0.20, stratify=labels, random_state=42
    )
    te_set = set(te_idx)
    for k, b in enumerate(livres):
        b["split"] = "test" if k in te_set else "train"

    out_dir = ROOT / "corpus" / "harmonise"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "corpus.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": {
                    "total_books": len(livres),
                    "duplicates_removed": len(doublons),
                    "themes": dict(Counter(labels)),
                    "split": "80/20 stratified random_state=42",
                },
                "books": livres,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Corpus harmonise sauvegarde : {out_path}")
    print(f"Total livres : {len(livres)} | Doublons retires : {len(doublons)}")
    for d in doublons:
        print("  Doublon retire :", d)
    print("Repartition par theme :", dict(Counter(labels)))
    print("Train / Test :", len(tr_idx), "/", len(te_idx))


if __name__ == "__main__":
    harmoniser()
