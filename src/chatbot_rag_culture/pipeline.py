"""Pipeline complet : collecte -> nettoyage/filtrage -> chunks -> vecteurs Mistral -> index Faiss.

Usage :
    uv run python -m chatbot_rag_culture.pipeline                    # tout
    uv run python -m chatbot_rag_culture.pipeline --skip-embeddings  # sans Mistral
    uv run python -m chatbot_rag_culture.pipeline --raw-file data/raw/xxx.json  # sans réseau

Fichiers produits (dossier data/, non versionné) :
    raw/openagenda_<zone>_<date>.json    réponse brute de l'API
    processed/events.parquet             1 ligne = 1 événement nettoyé
    processed/chunks.parquet             1 ligne = 1 chunk de texte (+ métadonnées)
    processed/embeddings.npy             vecteurs Mistral, ligne i <-> chunk i
    processed/embeddings_cache.parquet   cache des vecteurs déjà calculés
    processed/faiss_index/               base vectorielle Faiss (LangChain) + métadonnées
    processed/quality_report.json        rapport qualité (lignes écartées par motif)
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .config import DEFAULT_ZONE, LOOKBACK_DAYS, PROCESSED_DIR, RAW_DIR
from .embeddings import create_mistral_client, embed_chunks
from .openagenda import build_where_clause, fetch_events, load_raw, save_raw
from .preprocessing import check_events, chunk_events, prepare_events
from .vectorstore import build_from_processed

logger = logging.getLogger(__name__)


def run(
    raw_file: Path | None = None,
    skip_embeddings: bool = False,
    lookback_days: int = LOOKBACK_DAYS,
    output_dir: Path = PROCESSED_DIR,
) -> dict:
    now = datetime.now(timezone.utc)
    zone = DEFAULT_ZONE

    # 1. Collecte
    if raw_file:
        records = load_raw(raw_file)
        logger.info("%d événements chargés depuis %s", len(records), raw_file)
    else:
        since = (now - timedelta(days=lookback_days)).date()
        records = fetch_events(build_where_clause(zone, since))
        raw_path = RAW_DIR / f"openagenda_{zone.city}_{now:%Y%m%d}.json"
        save_raw(records, raw_path)
        logger.info("Données brutes sauvegardées : %s", raw_path)

    # 2. Nettoyage, filtrage, contrôle
    events, report = prepare_events(records, now=now, zone=zone, lookback_days=lookback_days)
    problems = check_events(events, now=now, zone=zone, lookback_days=lookback_days)
    if problems:
        raise RuntimeError(f"Contrôle qualité en échec : {problems}")

    # 3. Chunks
    chunks = chunk_events(events)
    report["chunks"] = len(chunks)

    output_dir.mkdir(parents=True, exist_ok=True)
    events.to_parquet(output_dir / "events.parquet", index=False)
    chunks.to_parquet(output_dir / "chunks.parquet", index=False)

    # 4. Vecteurs
    if skip_embeddings:
        logger.info("Vectorisation ignorée (--skip-embeddings)")
    else:
        vectors = embed_chunks(
            chunks, create_mistral_client(), cache_path=output_dir / "embeddings_cache.parquet"
        )
        np.save(output_dir / "embeddings.npy", vectors)
        report["dimension_vecteurs"] = int(vectors.shape[1])

        # 5. Base vectorielle Faiss (construite, vérifiée, enregistrée)
        report.update(build_from_processed(output_dir))

    report["date_execution"] = now.isoformat(timespec="seconds")
    (output_dir / "quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw-file", type=Path, help="Rejouer depuis une réponse brute sauvegardée")
    parser.add_argument("--skip-embeddings", action="store_true", help="Ne pas appeler Mistral")
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run(args.raw_file, args.skip_embeddings, args.lookback_days)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
