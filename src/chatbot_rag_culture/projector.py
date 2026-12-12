"""Export de la base vectorielle vers TensorFlow Embedding Projector.

Embedding Projector (https://projector.tensorflow.org) affiche des vecteurs en 2D/3D
(PCA, t-SNE, UMAP), avec recherche et coloration par métadonnée. Il n'a besoin
que de deux fichiers TSV :
  - vectors.tsv  : un vecteur par ligne, valeurs séparées par des tabulations ;
  - metadata.tsv : une ligne d'en-tête, puis une ligne par vecteur (même ordre).

Les vecteurs et métadonnées sont lus DANS l'index Faiss : on visualise bien ce qui
est indexé. Un point = un événement (premier chunk de chaque événement).

Usage :
    uv run python -m chatbot_rag_culture.projector          # échantillon de 5 000 événements
    uv run python -m chatbot_rag_culture.projector --all    # tous les événements (~90 Mo)
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from langchain_community.vectorstores import FAISS

from .config import PROCESSED_DIR
from .vectorstore import load_vectorstore

OUTPUT_DIR = PROCESSED_DIR / "projector"
DEFAULT_MAX_POINTS = 5_000  # au-delà, le navigateur devient lent

METADATA_COLUMNS = [
    "titre",
    "periode",  # « à venir / en cours » ou « passé » : utile pour colorer
    "mois_debut",
    "agenda_source",
    "mot_cle",
    "arrondissement",
    "lieu",
    "uid",
]


def _cell(value) -> str:
    """Valeur sûre pour un TSV : pas de tabulation ni de retour à la ligne."""
    if value is None:
        return "(inconnu)"
    text = re.sub(r"[\t\r\n]+", " ", str(value)).strip()
    return text or "(inconnu)"


def _arrondissement(postal_code: str | None) -> str | None:
    if postal_code and re.fullmatch(r"75\d{3}", postal_code):
        number = 16 if postal_code == "75116" else int(postal_code[-2:])
        if 1 <= number <= 20:
            return f"{number}e" if number > 1 else "1er"
    return None


def export_projector(
    store: FAISS,
    output_dir: Path = OUTPUT_DIR,
    max_points: int | None = DEFAULT_MAX_POINTS,
    now: datetime | None = None,
    seed: int = 0,
) -> dict:
    """Écrit vectors.tsv et metadata.tsv. Retourne un résumé de l'export."""
    now = now or datetime.now(timezone.utc)

    # Premier chunk de chaque événement : position dans l'index + métadonnées
    positions, metadatas = [], []
    for position, doc_id in sorted(store.index_to_docstore_id.items()):
        metadata = store.docstore.search(doc_id).metadata
        if metadata["chunk_index"] == 0:
            positions.append(position)
            metadatas.append(metadata)

    total = len(positions)
    if max_points is not None and total > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(total, max_points, replace=False))
        positions = [positions[i] for i in keep]
        metadatas = [metadatas[i] for i in keep]

    vectors = np.vstack([store.index.reconstruct(int(p)) for p in positions])

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_dir / "vectors.tsv", vectors, delimiter="\t", fmt="%.4f")

    lines = ["\t".join(METADATA_COLUMNS)]
    for md in metadatas:
        keywords = md.get("keywords") or []
        lines.append("\t".join([
            _cell(md["title"]),
            "à venir / en cours" if md["last_end_ts"] >= now.timestamp() else "passé",
            _cell(md["first_begin"][:7]),
            _cell(md.get("source_agenda")),
            _cell(keywords[0].lower() if keywords else None),
            _cell(_arrondissement(md.get("postal_code"))),
            _cell(md.get("location_name")),
            _cell(md["uid"]),
        ]))
    (output_dir / "metadata.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "evenements_dans_l_index": total,
        "points_exportes": len(positions),
        "dimension": int(vectors.shape[1]),
        "dossier": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export vers TensorFlow Embedding Projector")
    parser.add_argument("--all", action="store_true", help="Exporter tous les événements")
    parser.add_argument("--max-points", type=int, default=DEFAULT_MAX_POINTS)
    args = parser.parse_args()

    summary = export_projector(load_vectorstore(), max_points=None if args.all else args.max_points)
    for key, value in summary.items():
        print(f"{key} : {value}")
    print("\nOuvrez https://projector.tensorflow.org, cliquez sur « Load », puis chargez "
          "vectors.tsv (étape 1) et metadata.tsv (étape 2).")


if __name__ == "__main__":
    main()
