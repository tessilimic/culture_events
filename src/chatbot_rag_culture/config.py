"""Configuration du projet : chemins, zone géographique, période et secrets.

La clé API Mistral n'est jamais écrite dans le code. Elle est lue :
  1. depuis une variable d'environnement MISTRAL_API_KEY déjà définie, ou
  2. depuis un fichier .env à la racine du projet (ignoré par Git).
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# --- Chemins -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Dossier des données : modifiable avec la variable DATA_DIR (ex. volume Docker).
DATA_DIR = Path(os.getenv("DATA_DIR") or PROJECT_ROOT / "data")
RAW_DIR = DATA_DIR / "raw"  # Réponses brutes de l'API Open Agenda
PROCESSED_DIR = DATA_DIR / "processed"  # Données nettoyées et vecteurs

# Charge le fichier .env (s'il existe) dans les variables d'environnement.
# Une variable déjà définie dans le système n'est pas écrasée.
load_dotenv(PROJECT_ROOT / ".env")


# --- Zone géographique -------------------------------------------------------
@dataclass(frozen=True)
class Zone:
    """Zone géographique ciblée par le chatbot.

    Un événement est retenu s'il est rattaché administrativement à la zone
    (ville ou code postal) ET si ses coordonnées GPS tombent dans la zone.
    Le double contrôle écarte les saisies incohérentes d'Open Agenda
    (ex. ville « Paris » avec des coordonnées dans la Somme).
    """

    name: str
    city: str  # Nom de ville normalisé (minuscules, sans accents)
    postal_prefix: str  # Préfixe des codes postaux de la zone
    department: str
    # Rectangle englobant : (lat_min, lon_min, lat_max, lon_max)
    bbox: tuple[float, float, float, float]


# Limites de Paris intra-muros (bois de Boulogne et de Vincennes inclus),
# avec une marge d'environ 200 m.
PARIS = Zone(
    name="Paris",
    city="paris",
    postal_prefix="75",
    department="Paris",
    bbox=(48.8136, 2.2221, 48.9041, 2.4719),
)

DEFAULT_ZONE = PARIS

# --- Période -----------------------------------------------------------------
# On garde les événements dont la dernière date est postérieure à
# (aujourd'hui - LOOKBACK_DAYS) : 1 an d'historique + tous les événements à venir.
LOOKBACK_DAYS = 365
# Dates aberrantes observées dans Open Agenda : début le 01/01/2032 à 01h00
# (date bidon par défaut), fin en l'an 2503…
# - un événement qui COMMENCE au-delà de cet horizon est écarté ;
MAX_FUTURE_DAYS = 3 * 365
# - un événement qui SE TERMINE au-delà de cet horizon est écarté
#   (plus large : une exposition peut légitimement durer plusieurs années).
MAX_END_DAYS = 10 * 365

# --- Mistral -----------------------------------------------------------------
MISTRAL_EMBED_MODEL = "mistral-embed"


def get_mistral_api_key() -> str:
    """Retourne la clé API Mistral, ou lève une erreur explicite si elle manque."""
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key or api_key == "votre_cle_api_mistral":
        raise RuntimeError(
            "Clé API Mistral introuvable. Copiez .env.example en .env "
            "et renseignez MISTRAL_API_KEY (voir README.md)."
        )
    return api_key
