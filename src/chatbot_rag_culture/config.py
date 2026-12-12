"""Configuration du projet : chargement des secrets depuis l'environnement.

La clé API Mistral n'est jamais écrite dans le code. Elle est lue :
  1. depuis une variable d'environnement MISTRAL_API_KEY déjà définie, ou
  2. depuis un fichier .env à la racine du projet (ignoré par Git).
"""

import os

from dotenv import load_dotenv

# Charge le fichier .env (s'il existe) dans les variables d'environnement.
# Une variable déjà définie dans le système n'est pas écrasée.
load_dotenv()


def get_mistral_api_key() -> str:
    """Retourne la clé API Mistral, ou lève une erreur explicite si elle manque."""
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Clé API Mistral introuvable. Copiez .env.example en .env "
            "et renseignez MISTRAL_API_KEY (voir README.md)."
        )
    return api_key
