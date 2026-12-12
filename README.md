# Chatbot RAG – Événements culturels

## Objectifs

Construire un chatbot intelligent capable de répondre aux questions des utilisateurs sur les **événements culturels à venir**, grâce à un système **RAG** (*Retrieval-Augmented Generation*) :

1. **Collecter** des données d'événements culturels (titre, lieu, dates, description…).
2. **Indexer** ces données dans une base vectorielle (embeddings).
3. **Retrouver** les événements pertinents pour une question donnée.
4. **Générer** une réponse en langage naturel avec un LLM, à partir des événements retrouvés.

## Structure du projet

```
.
├── src/
│   └── chatbot_rag_culture/  # Code source du package Python
│       └── __init__.py
├── .venv/                 # Environnement virtuel (local, non versionné)
├── .gitignore             # Fichiers exclus du dépôt Git
├── .python-version        # Version de Python utilisée (3.11)
├── pyproject.toml         # Métadonnées du projet et dépendances
├── uv.lock                # Versions exactes des dépendances (géré par uv)
├── requirements.txt       # Dépendances figées, pour une installation avec pip
└── README.md
```

## Instructions de reproduction

Prérequis : **Python 3.11+** et Git.

### 1. Cloner le dépôt

```bash
git clone <url-du-depot>
cd <nom-du-depot>
```

### 2a. Installation avec uv (recommandée)

[uv](https://docs.astral.sh/uv/) crée l'environnement `.venv` et installe les versions exactes du `uv.lock` :

```bash
uv sync
```

### 2b. Installation avec pip

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 3. Lancer les notebooks

Ouvrir le dossier dans VS Code (ou Jupyter) et sélectionner le noyau Python de `.venv`.

### Mettre à jour les dépendances

Après l'ajout d'une dépendance (`uv add <paquet>`), régénérer `requirements.txt` :

```bash
uv export --format requirements-txt --no-hashes --no-emit-project --no-header -o requirements.txt
```
