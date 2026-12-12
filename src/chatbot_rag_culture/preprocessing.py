"""Nettoyage, filtrage et structuration des événements avec pandas.

Entrée  : les enregistrements bruts d'Open Agenda (liste de dictionnaires).
Sorties :
  - ``prepare_events`` : un DataFrame d'événements propres (1 ligne = 1 événement)
    et un rapport qualité (nombre de lignes écartées, par motif) ;
  - ``chunk_events`` : un DataFrame de « chunks » de texte, prêts à être vectorisés
    puis indexés dans la base vectorielle.

Données manquantes ou incorrectes, règles appliquées :
  - sans identifiant ou sans titre                      -> écarté ;
  - identifiant en double                               -> on garde la version la plus récente ;
  - dates absentes, illisibles ou début > fin           -> écarté ;
  - début dans plus de 3 ans (ex. 01/01/2032 par défaut)
    ou fin dans plus de 10 ans (ex. an 2503)             -> écarté ;
  - hors zone (ville/code postal OU coordonnées GPS)    -> écarté ;
  - terminé depuis plus de ``lookback_days``            -> écarté ;
  - coordonnées hors bornes, âges incohérents           -> remplacés par NaN ;
  - description absente                                 -> conservé (titre, dates et lieu
    restent utiles), mais compté dans le rapport.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import DEFAULT_ZONE, LOOKBACK_DAYS, MAX_END_DAYS, MAX_FUTURE_DAYS, Zone

# Correspondance colonnes Open Agenda -> colonnes du projet
COLUMNS = {
    "uid": "uid",
    "title_fr": "title",
    "description_fr": "short_description",
    "longdescription_fr": "long_description",
    "keywords_fr": "keywords",
    "conditions_fr": "conditions",
    "daterange_fr": "date_range",
    "firstdate_begin": "first_begin",
    "lastdate_end": "last_end",
    "timings": "timings",
    "updatedat": "updated_at",
    "location_name": "location_name",
    "location_address": "address",
    "location_postalcode": "postal_code",
    "location_city": "city",
    "location_department": "department",
    "location_region": "region",
    "location_coordinates": "coordinates",
    "status": "status",
    "attendancemode": "attendance_mode",
    "age_min": "age_min",
    "age_max": "age_max",
    "canonicalurl": "url",
    "originagenda_title": "source_agenda",
}

# Colonnes du DataFrame final, dans l'ordre
OUTPUT_COLUMNS = [
    "uid",
    "title",
    "description",
    "keywords",
    "date_range",
    "first_begin",
    "last_end",
    "occurrences",
    "location_name",
    "address",
    "postal_code",
    "city",
    "lat",
    "lon",
    "status",
    "attendance_mode",
    "conditions",
    "age_min",
    "age_max",
    "url",
    "source_agenda",
    "updated_at",
    "document",
]

STATUS_SCHEDULED = "Programmé"
ATTENDANCE_ON_SITE = "Sur place"


# --- Nettoyage des valeurs unitaires -----------------------------------------
def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    return isinstance(value, str) and not value.strip()


def clean_text(value: Any) -> str | None:
    """Convertit du HTML/Markdown léger en texte brut. Retourne None si vide."""
    if _is_missing(value):
        return None
    text = html.unescape(str(value))
    # Les fins de blocs HTML deviennent des retours à la ligne
    text = re.sub(r"<\s*(br|/p|/li|/h\d|/div)\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)  # balises restantes
    text = re.sub(r"\*\*|__", "", text)  # gras Markdown
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    return text or None


def extract_label(value: Any, lang: str = "fr") -> str | None:
    """Extrait le libellé d'un champ Open Agenda de type ``{"id":..,"label":{..}}``.

    Le champ peut arriver sous forme de dictionnaire, de chaîne JSON ou de texte simple.
    """
    if _is_missing(value):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped.startswith("{"):
            return stripped
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return None
    if isinstance(value, dict):
        label = value.get("label")
        if isinstance(label, dict):
            text = label.get(lang) or next((v for v in label.values() if v), None)
            return str(text).strip() if text else None
        if isinstance(label, str) and label.strip():
            return label.strip()
    return None


def parse_keywords(value: Any) -> list[str]:
    """Normalise les mots-clés en liste de chaînes uniques (ordre conservé)."""
    if _is_missing(value):
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            value = parsed if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            value = value.split(",")
    if not isinstance(value, (list, tuple)):
        return []
    keywords: list[str] = []
    for item in value:
        word = clean_text(item)
        if word and word.lower() not in {k.lower() for k in keywords}:
            keywords.append(word)
    return keywords


def parse_coordinates(value: Any) -> tuple[float | None, float | None]:
    """Retourne (lat, lon), ou (None, None) si absentes ou hors bornes."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None, None
    if not isinstance(value, dict):
        return None, None
    try:
        lat, lon = float(value["lat"]), float(value["lon"])
    except (KeyError, TypeError, ValueError):
        return None, None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None, None
    return lat, lon


MAX_OCCURRENCES = 500  # séances conservées par événement (les plus anciennes sont ignorées)


def parse_timings(
    value: Any, first_begin: pd.Timestamp, last_end: pd.Timestamp, cutoff: pd.Timestamp
) -> list[dict[str, str]]:
    """Séances d'un événement : liste de {"begin", "end"} (ISO, UTC), triée.

    Seules les séances qui se terminent après ``cutoff`` sont gardées. Si le champ est
    absent ou illisible, on se rabat sur une séance unique [first_begin, last_end].
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = None
    occurrences = []
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                continue
            begin = pd.to_datetime(item.get("begin"), utc=True, errors="coerce")
            end = pd.to_datetime(item.get("end"), utc=True, errors="coerce")
            if pd.isna(begin) or pd.isna(end) or begin > end or end < cutoff:
                continue
            occurrences.append((begin, end))
    if not occurrences and pd.notna(first_begin) and pd.notna(last_end):
        occurrences = [(first_begin, last_end)]
    occurrences = sorted(set(occurrences))[-MAX_OCCURRENCES:]
    return [{"begin": b.isoformat(), "end": e.isoformat()} for b, e in occurrences]


def normalize_city(value: Any) -> str | None:
    """Normalise un nom de ville : « 75018 PARIS », « Paris 20ème » -> « paris »."""
    if _is_missing(value):
        return None
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"\d+\s*(er|e|eme|ème)?\b", " ", text)  # codes postaux, arrondissements
    text = re.sub(r"\b(arrondissement|cedex)\b", " ", text)
    text = re.sub(r"[^a-z\- ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    return text or None


# --- Filtres ------------------------------------------------------------------
def _mentions(text: str, city: str) -> bool:
    """Vrai si ``text`` contient le nom de ville comme mot isolé.

    « 12 rue de Rivoli, Paris » -> vrai ; « Le Touquet-Paris-Plage » -> faux.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.search(rf"(?<![\w-]){re.escape(city)}(?![\w-])", text) is not None


def location_mask(df: pd.DataFrame, zone: Zone) -> pd.Series:
    """Masque des événements situés dans la zone.

    Règle administrative, la ville saisie fait foi :
      - ville == zone                                          -> OK ;
      - code postal de la zone et ville absente                -> OK ;
      - code postal de la zone, AUTRE ville, mais l'adresse
        ou le nom du lieu mentionne la zone (« Parigi, rue de Rivoli, paris ») -> OK ;
      - sinon (ex. « Bagnolet, 75020, … 93170 Bagnolet »)       -> écarté.
    Règle géographique : coordonnées dans le rectangle de la zone, ou absentes.
    Les deux règles doivent être vraies.
    """
    city = df["city"].map(normalize_city)
    city_ok = city.eq(zone.city)
    city_missing = city.isna()
    postal = df["postal_code"].astype("string").str.strip()
    postal_ok = postal.str.fullmatch(rf"{zone.postal_prefix}\d{{3}}").fillna(False).astype(bool)
    place = (df["address"].fillna("").astype(str) + " " + df["location_name"].fillna("").astype(str))
    place_mentions_zone = place.map(lambda text: _mentions(text, zone.city)).astype(bool)
    administrative_ok = city_ok | (postal_ok & (city_missing | place_mentions_zone))

    lat_min, lon_min, lat_max, lon_max = zone.bbox
    has_coords = df["lat"].notna() & df["lon"].notna()
    in_bbox = df["lat"].between(lat_min, lat_max) & df["lon"].between(lon_min, lon_max)
    geo_ok = in_bbox | ~has_coords

    return administrative_ok & geo_ok


def period_mask(
    df: pd.DataFrame,
    now: datetime,
    lookback_days: int = LOOKBACK_DAYS,
) -> pd.Series:
    """Événements dont la dernière date est dans les ``lookback_days`` derniers jours ou à venir."""
    cutoff = pd.Timestamp(now - timedelta(days=lookback_days))
    return df["last_end"] >= cutoff


# --- Construction du texte à vectoriser ---------------------------------------
def _text(row: pd.Series, key: str) -> str | None:
    """Valeur texte d'une ligne, ou None si absente (None, NaN, chaîne vide)."""
    value = row.get(key)
    return value if isinstance(value, str) and value.strip() else None


def build_header(row: pd.Series) -> str:
    """En-tête factuel d'un événement (titre, dates, lieu, infos pratiques)."""
    lines = [f"Titre : {row['title']}"]
    if _text(row, "date_range"):
        lines.append(f"Dates : {row['date_range']}")

    place_parts = [p for p in (_text(row, "location_name"), _text(row, "address")) if p]
    if len(place_parts) == 2 and place_parts[0].lower() in place_parts[1].lower():
        place_parts = [place_parts[1]]  # évite « Lieu X, Lieu X, 75000 Paris »
    if place_parts:
        lines.append(f"Lieu : {', '.join(place_parts)}")

    keywords = row.get("keywords")
    if isinstance(keywords, (list, tuple)) and len(keywords) > 0:
        lines.append(f"Mots-clés : {', '.join(keywords)}")
    if _text(row, "conditions"):
        lines.append(f"Tarifs et conditions : {row['conditions']}")

    age_min, age_max = row.get("age_min"), row.get("age_max")
    if pd.notna(age_min) and pd.notna(age_max):
        lines.append(f"Âge : de {int(age_min)} à {int(age_max)} ans")
    elif pd.notna(age_min):
        lines.append(f"Âge : à partir de {int(age_min)} ans")
    elif pd.notna(age_max):
        lines.append(f"Âge : jusqu'à {int(age_max)} ans")

    status = _text(row, "status")
    if status and status != STATUS_SCHEDULED:
        lines.append(f"Statut : {status}")
    mode = _text(row, "attendance_mode")
    if mode and mode != ATTENDANCE_ON_SITE:
        lines.append(f"Format : {mode}")
    return "\n".join(lines)


def build_document(row: pd.Series) -> str:
    """Texte complet d'un événement : en-tête + description."""
    header = build_header(row)
    description = _text(row, "description")
    return f"{header}\nDescription : {description}" if description else header


def _best_description(short: str | None, long: str | None) -> str | None:
    """Privilégie la description longue ; la courte est souvent tronquée (« ... »)."""
    if long:
        return long
    if short:
        return re.sub(r"\s*(\.\.\.|…)$", "", short)
    return None


# --- Pipeline de préparation --------------------------------------------------
def prepare_events(
    records: list[dict[str, Any]] | pd.DataFrame,
    now: datetime | None = None,
    zone: Zone = DEFAULT_ZONE,
    lookback_days: int = LOOKBACK_DAYS,
    max_future_days: int = MAX_FUTURE_DAYS,
    max_end_days: int = MAX_END_DAYS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Nettoie, filtre et structure les événements bruts.

    Returns:
        (events, report) : le DataFrame final et le rapport qualité
        ``{motif: nombre de lignes concernées}``.
    """
    now = now or datetime.now(timezone.utc)
    raw = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    # Robustesse : une colonne absente de la réponse est créée vide.
    for column in COLUMNS:
        if column not in raw.columns:
            raw[column] = None
    df = raw[list(COLUMNS)].rename(columns=COLUMNS).astype(object)

    report: dict[str, int] = {"total_brut": len(df)}

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal df
        report[reason] = int(mask.sum())
        df = df.loc[~mask]

    # 1. Textes
    df["uid"] = df["uid"].map(lambda v: None if _is_missing(v) else str(v).strip())
    for column in ["title", "short_description", "long_description", "conditions",
                   "date_range", "location_name", "address", "city", "source_agenda"]:
        df[column] = df[column].map(clean_text)
    df["postal_code"] = df["postal_code"].map(
        lambda v: None if _is_missing(v) else str(v).strip()
    )
    df["keywords"] = df["keywords"].map(parse_keywords)
    df["status"] = df["status"].map(extract_label)
    df["attendance_mode"] = df["attendance_mode"].map(extract_label)

    # 2. Dates (tout en UTC ; une date illisible devient NaT)
    for column in ["first_begin", "last_end", "updated_at"]:
        df[column] = pd.to_datetime(df[column], utc=True, errors="coerce")

    # 3. Coordonnées et âges
    coords = df["coordinates"].map(parse_coordinates)
    df["lat"] = pd.to_numeric(coords.map(lambda c: c[0]), errors="coerce")
    df["lon"] = pd.to_numeric(coords.map(lambda c: c[1]), errors="coerce")
    for column in ["age_min", "age_max"]:
        ages = pd.to_numeric(df[column], errors="coerce")
        df[column] = ages.where(ages.between(0, 120))
    inconsistent_ages = df["age_min"] > df["age_max"]
    report["ages_incoherents_corriges"] = int(inconsistent_ages.sum())
    df.loc[inconsistent_ages, ["age_min", "age_max"]] = float("nan")

    # 4. Lignes inexploitables
    drop(df["uid"].isna(), "sans_identifiant")
    df = df.sort_values("updated_at", ascending=False, na_position="last")
    drop(df["uid"].duplicated(keep="first"), "doublons")
    drop(df["title"].isna(), "sans_titre")
    drop(df["first_begin"].isna() | df["last_end"].isna(), "dates_manquantes")
    drop(df["first_begin"] > df["last_end"], "dates_incoherentes")
    start_horizon = pd.Timestamp(now + timedelta(days=max_future_days))
    end_horizon = pd.Timestamp(now + timedelta(days=max_end_days))
    drop((df["first_begin"] > start_horizon) | (df["last_end"] > end_horizon), "dates_aberrantes")

    # 5. Filtres métier : zone et période
    drop(~location_mask(df, zone), "hors_zone")
    drop(~period_mask(df, now, lookback_days), "hors_periode")

    # 6. Séances exactes (utiles pour répondre « ce week-end », « samedi »…)
    cutoff = pd.Timestamp(now - timedelta(days=lookback_days))
    df["occurrences"] = [
        parse_timings(t, b, e, cutoff)
        for t, b, e in zip(df["timings"], df["first_begin"], df["last_end"])
    ]

    # 7. Description et document final
    df["description"] = [
        _best_description(s, l)
        for s, l in zip(df["short_description"], df["long_description"])
    ]
    report["sans_description_conserves"] = int(df["description"].isna().sum())
    df["document"] = df.apply(build_document, axis=1) if len(df) else pd.Series(dtype=object)

    df = df.sort_values(["first_begin", "uid"]).reset_index(drop=True)
    df = df[OUTPUT_COLUMNS]
    for column in ["age_min", "age_max", "lat", "lon"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
    report["total_final"] = len(df)
    return df, report


def check_events(
    df: pd.DataFrame,
    now: datetime,
    zone: Zone = DEFAULT_ZONE,
    lookback_days: int = LOOKBACK_DAYS,
) -> list[str]:
    """Vérifie les invariants du jeu final. Retourne la liste des problèmes (vide = OK).

    Utilisée par le pipeline et par les tests, sur des données réelles comme fictives.
    """
    problems = []
    if df.empty:
        problems.append("aucun événement")
        return problems
    if df["uid"].duplicated().any():
        problems.append("identifiants en double")
    if df["title"].isna().any():
        problems.append("titres manquants")
    if df["document"].isna().any() or (df["document"].str.len() == 0).any():
        problems.append("documents vides")
    if not location_mask(df, zone).all():
        problems.append(f"{int((~location_mask(df, zone)).sum())} événements hors zone")
    if not period_mask(df, now, lookback_days).all():
        problems.append(f"{int((~period_mask(df, now, lookback_days)).sum())} événements hors période")
    if (df["first_begin"] > df["last_end"]).any():
        problems.append("dates de début postérieures aux dates de fin")
    return problems


# --- Découpage en chunks pour la base vectorielle ------------------------------
def chunk_events(
    events: pd.DataFrame,
    chunk_size: int = 1500,
    chunk_overlap: int = 150,
) -> pd.DataFrame:
    """Découpe chaque événement en chunks de texte autonomes.

    Chaque chunk reprend l'en-tête de l'événement (titre, dates, lieu…), pour
    qu'un passage de description retrouvé seul reste compréhensible.
    Les descriptions courtes donnent un seul chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    rows = []
    for event in events.itertuples(index=False):
        row = pd.Series(event._asdict())
        header = build_header(row)
        description = _text(row, "description")
        pieces = splitter.split_text(description) if description else [None]
        for index, piece in enumerate(pieces):
            text = header if piece is None else f"{header}\nDescription : {piece}"
            rows.append(
                {
                    "chunk_id": f"{row['uid']}-{index}",
                    "uid": row["uid"],
                    "chunk_index": index,
                    "n_chunks": len(pieces),
                    "text": text,
                    "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    # Métadonnées utiles au filtrage / à l'affichage côté chatbot
                    "title": row["title"],
                    "first_begin": row["first_begin"],
                    "last_end": row["last_end"],
                    "location_name": row["location_name"],
                    "url": row["url"],
                }
            )
    return pd.DataFrame(rows)
