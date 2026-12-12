"""Collecte des événements Open Agenda.

Source : le jeu de données public « Événements publics OpenAgenda », exposé par
OpenDataSoft (mis à jour quotidiennement, accessible sans clé API) :
https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/

Le filtrage côté serveur est volontairement LARGE (variantes de noms de ville,
codes postaux, département) : il sert à limiter le volume téléchargé. Le filtrage
PRÉCIS (zone + période + qualité) est fait ensuite avec pandas, dans
``preprocessing.py``, où il est testé unitairement.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import requests

from .config import Zone

logger = logging.getLogger(__name__)

DATASET_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "evenements-publics-openagenda"
)
# L'endpoint d'export n'a pas la limite de 10 000 résultats de l'endpoint /records.
EXPORT_URL = f"{DATASET_URL}/exports/json"

# Champs utiles pour le chatbot (on ignore images, contacts, etc.).
FIELDS = [
    "uid",
    "title_fr",
    "description_fr",
    "longdescription_fr",
    "keywords_fr",
    "conditions_fr",
    "daterange_fr",
    "firstdate_begin",
    "lastdate_end",
    "timings",  # séances exactes (début/fin de chaque occurrence)
    "updatedat",
    "location_name",
    "location_address",
    "location_postalcode",
    "location_city",
    "location_department",
    "location_region",
    "location_coordinates",
    "status",
    "attendancemode",
    "age_min",
    "age_max",
    "canonicalurl",
    "originagenda_title",  # agenda source : permet d'exclure des agendas non culturels
]


def build_where_clause(zone: Zone, since: date) -> str:
    """Construit la clause ODSQL de pré-filtrage (zone élargie + période).

    Args:
        zone: zone géographique ciblée.
        since: on garde les événements dont la dernière date est >= ``since``.
    """
    location = (
        f"search(location_city, '{zone.name}') "
        f"OR startswith(location_postalcode, '{zone.postal_prefix}') "
        f"OR location_department = '{zone.department}'"
    )
    return f"({location}) AND lastdate_end >= date'{since.isoformat()}'"


def fetch_events(
    where: str,
    fields: list[str] | None = None,
    limit: int | None = None,
    session: requests.Session | None = None,
    timeout: float = 300,
) -> list[dict[str, Any]]:
    """Télécharge les événements correspondant à la clause ``where``.

    Args:
        where: clause ODSQL (voir ``build_where_clause``).
        fields: champs à récupérer (par défaut ``FIELDS``).
        limit: nombre maximum d'événements (``None`` = tous).
        session: session HTTP (injectable pour les tests).
        timeout: délai maximum en secondes.

    Returns:
        La liste des événements bruts (un dictionnaire par événement).

    Raises:
        requests.HTTPError: si l'API répond par une erreur.
        ValueError: si la réponse n'a pas le format attendu.
    """
    params: dict[str, Any] = {"where": where, "select": ",".join(fields or FIELDS)}
    if limit is not None:
        params["limit"] = limit

    http = session or requests.Session()
    logger.info("Téléchargement Open Agenda : %s", where)
    response = http.get(EXPORT_URL, params=params, timeout=timeout)
    response.raise_for_status()
    response.encoding = "utf-8"
    data = response.json()

    if not isinstance(data, list):
        raise ValueError(f"Réponse inattendue de l'API Open Agenda : {str(data)[:200]}")
    logger.info("%d événements téléchargés", len(data))
    return data


def save_raw(records: list[dict[str, Any]], path: Path) -> Path:
    """Sauvegarde la réponse brute (utile pour rejouer le nettoyage sans réseau)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return path


def load_raw(path: Path) -> list[dict[str, Any]]:
    """Recharge une réponse brute sauvegardée par ``save_raw``."""
    return json.loads(path.read_text(encoding="utf-8"))
