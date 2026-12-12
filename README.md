# Chatbot RAG – Événements culturels

## Objectifs

Construire un chatbot intelligent capable de répondre aux questions des utilisateurs sur les **événements culturels à venir**, grâce à un système **RAG** (*Retrieval-Augmented Generation*) :

1. **Collecter** des données d'événements culturels (titre, lieu, dates, description…).
2. **Indexer** ces données dans une base vectorielle **FAISS**, à partir d'embeddings **Hugging Face** calculés en local.
3. **Retrouver** les événements les plus pertinents pour une question donnée.
4. **Générer** une réponse en langage naturel avec un LLM **Mistral**, à partir des événements retrouvés.

## Stack technique

| Rôle | Librairie | Remarque |
|---|---|---|
| Orchestration RAG | `langchain`, `langchain-community` | |
| Base vectorielle | `faiss-cpu` | Version CPU : aucune carte graphique requise |
| Embeddings | `langchain-huggingface`, `sentence-transformers` | Modèles exécutés en local |
| Calcul (embeddings) | `torch` (version CPU) | Les librairies CUDA (plusieurs Go) ne sont pas téléchargées |
| LLM | `mistralai` | Nécessite une clé API Mistral |
| Secrets | `python-dotenv` | Lecture de la clé depuis `.env` |
| Notebooks | `jupyter`, `ipykernel` | |

## Structure du projet

```
.
├── notebooks/
│   └── 01_imports_et_configuration.ipynb   # Imports et initialisation du client Mistral
├── src/
│   └── chatbot_rag_culture/     # Code source du package Python
│       ├── __init__.py
│       └── config.py            # Lecture de la clé API Mistral (.env / variable d'env.)
├── .venv/                       # Environnement virtuel (local, NON versionné)
├── .env                         # Vos secrets (local, NON versionné) : à créer
├── .env.example                 # Modèle du fichier .env (versionné, sans vraie clé)
├── .gitignore                   # Fichiers exclus du dépôt Git
├── .python-version              # Version de Python utilisée (3.11)
├── pyproject.toml               # Métadonnées du projet et dépendances
├── uv.lock                      # Versions exactes des dépendances (géré par uv)
├── requirements.txt             # Mêmes versions figées, pour une installation avec pip
└── README.md
```

## Lancer le projet en local

**Prérequis :**
- **Python 3.11 ou plus** ;
- **Git** ;
- une **clé API Mistral**, à créer gratuitement sur [console.mistral.ai](https://console.mistral.ai/api-keys) ;
- recommandé : **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, qui installe aussi la bonne version de Python si besoin.

Aucune carte graphique n'est nécessaire : tout tourne sur CPU.

### 1. Récupérer le code

```bash
git clone https://github.com/tessilimic/culture_events.git
cd culture_events
```

### 2. Installer les dépendances

**Option A, avec uv (recommandée).** Une seule commande crée le dossier `.venv` et installe exactement les versions de `uv.lock` :

```bash
uv sync
```

**Option B, avec pip :**

```bash
# Créer l'environnement virtuel dans le dossier .venv
python -m venv .venv

# L'activer
# Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# macOS / Linux :
source .venv/bin/activate

# Installer les dépendances figées (torch en version CPU, via l'index déclaré dans le fichier),
# puis le package du projet en mode éditable
pip install -r requirements.txt
pip install -e .
```

> La première installation est un peu longue (environ 1 Go, surtout à cause de `torch`).

### 3. Configurer la clé API Mistral

La clé ne doit **jamais** apparaître dans le code ni dans Git. Copiez le modèle, puis remplacez la valeur par votre clé :

```bash
# Windows (PowerShell)
Copy-Item .env.example .env
# macOS / Linux
cp .env.example .env
```

```dotenv
# .env
MISTRAL_API_KEY=votre_vraie_cle
```

Le fichier `.env` est listé dans `.gitignore` et ne sera donc jamais commité.
Vous pouvez aussi définir une variable d'environnement `MISTRAL_API_KEY` : elle est prioritaire sur le fichier `.env`.

### 4. Enregistrer le noyau Jupyter du projet

À faire **une seule fois** après l'installation. Cette commande garantit que les notebooks utilisent le Python du `.venv`, et non un Python installé ailleurs sur la machine :

```bash
# Avec uv
uv run python -m ipykernel install --sys-prefix --name chatbot-rag-culture --display-name "Python (chatbot-rag-culture)"
# Avec pip (environnement activé)
python -m ipykernel install --sys-prefix --name chatbot-rag-culture --display-name "Python (chatbot-rag-culture)"
```

### 5. Ouvrir les notebooks

```bash
# Avec uv (pas besoin d'activer l'environnement)
uv run jupyter lab
# Avec pip (environnement activé)
jupyter lab
```

Ouvrez ensuite `notebooks/01_imports_et_configuration.ipynb` et vérifiez que le noyau sélectionné en haut à droite est **Python (chatbot-rag-culture)**. Lancez toutes les cellules. Si la dernière affiche `Client Mistral initialisé.`, tout est prêt.

**Avec VS Code :** ouvrez le dossier du projet, ouvrez le notebook, puis *Select Kernel* → *Python Environments* → `.venv`.

### En cas de problème

| Symptôme | Cause probable / solution |
|---|---|
| `RuntimeError: Clé API Mistral introuvable` | Le fichier `.env` manque ou ne contient pas `MISTRAL_API_KEY` (étape 3). |
| `ModuleNotFoundError` dans un notebook | Le notebook n'utilise pas le noyau du projet : refaites l'étape 4 et sélectionnez **Python (chatbot-rag-culture)**. |
| `DeprecationWarning: langchain-community is being sunset` | Simple avertissement, sans conséquence : voir la note ci-dessous. |

## Notes techniques

**Imports.** Certains tutoriels utilisent des imports qui ne fonctionnent plus avec les versions actuelles des librairies. Voici leurs équivalents :

| Ancien import | Import utilisé dans ce projet |
|---|---|
| `from langchain.vectorstores import FAISS` | `from langchain_community.vectorstores import FAISS` |
| `from langchain.embeddings import HuggingFaceEmbeddings` | `from langchain_huggingface import HuggingFaceEmbeddings` |
| `from mistral import MistralClient` | `from mistralai.client import Mistral` |

`langchain-community` n'est plus activement maintenu, mais l'intégration FAISS n'a pas encore de paquet officiel qui le remplace. Elle reste fonctionnelle.

**CPU uniquement.** Le projet utilise `faiss-cpu` plutôt que `faiss-gpu`. `torch` est installé depuis l'index CPU officiel de PyTorch : cette règle est déclarée dans `[tool.uv.sources]` de `pyproject.toml` et dans l'en-tête de `requirements.txt`.

## Mettre à jour les dépendances

Ajoutez un paquet avec uv, puis régénérez `requirements.txt` pour que les deux fichiers restent synchronisés :

```bash
uv add <paquet>
uv export --format requirements-txt --no-hashes --no-emit-project --no-header --emit-index-url -o requirements.txt
```
