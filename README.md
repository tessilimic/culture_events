# Chatbot RAG – Événements culturels

## Objectifs

Construire un chatbot intelligent capable de répondre aux questions des utilisateurs sur les **événements culturels à venir**, grâce à un système **RAG** (*Retrieval-Augmented Generation*) :

1. **Collecter** des données d'événements culturels (titre, lieu, dates, description…).
2. **Indexer** ces données dans une base vectorielle **FAISS**, à partir d'embeddings **Hugging Face** calculés en local.
3. **Retrouver** les événements les plus pertinents pour une question donnée.
4. **Générer** une réponse en langage naturel avec un LLM **Mistral**, à partir des événements retrouvés.
5. **Exposer** le chatbot via une **API REST** (FastAPI) avec une interface web simple, et **évaluer**
   automatiquement la qualité des réponses avec **Ragas**.

## Stack technique

| Rôle | Librairie | Remarque |
|---|---|---|
| Collecte | `requests` | API publique Open Agenda (OpenDataSoft), sans clé |
| Manipulation des données | `pandas`, `pyarrow` | Nettoyage, filtres, stockage Parquet |
| Orchestration RAG | `langchain`, `langchain-community` | |
| Base vectorielle | `faiss-cpu` | Version CPU : aucune carte graphique requise |
| Embeddings | `langchain-huggingface`, `sentence-transformers` | Modèles exécutés en local |
| Calcul (embeddings) | `torch` (version CPU) | Les librairies CUDA (plusieurs Go) ne sont pas téléchargées |
| Vecteurs (embeddings) | `mistralai` (`mistral-embed`) | Nécessite une clé API Mistral |
| LLM (chatbot) | `langchain-mistralai` (`mistral-small`, `mistral-medium`) | Nécessite une clé API Mistral |
| API REST | `fastapi`, `uvicorn` | Endpoints `/ask`, `/rebuild`, interface web, documentation `/docs` |
| Évaluation | `ragas` | Fidélité, pertinence, couverture documentaire (juge : Mistral) |
| Conteneur | Docker (`python:3.11-slim`, uv) | API exécutable partout, sans installer Python |
| Secrets | `python-dotenv` | Lecture de la clé depuis `.env` |
| Notebooks | `jupyter`, `ipykernel` | |
| Tests | `pytest`, `httpx` | `httpx` : client de test de l'API |

## Structure du projet

```
.
├── notebooks/
│   ├── 01_imports_et_configuration.ipynb   # Imports et initialisation du client Mistral
│   ├── 02_collecte_et_verification.ipynb   # Contrôle des données : zone, période, qualité, vecteurs
│   ├── 03_base_vectorielle_faiss.ipynb     # Index Faiss : vérification, choix de l'algorithme, recherches
│   └── 04_chatbot_rag.ipynb                # Démonstration du chatbot (scénarios, sources, scores)
├── src/
│   └── chatbot_rag_culture/     # Code source du package Python
│       ├── config.py            # Zone (Paris), période, chemins, clé API Mistral
│       ├── openagenda.py        # Collecte des événements via l'API Open Agenda
│       ├── preprocessing.py     # Nettoyage, filtres et structuration (pandas)
│       ├── embeddings.py        # Vectorisation avec Mistral (lots, reprises, cache)
│       ├── vectorstore.py       # Base vectorielle Faiss via LangChain : index, métadonnées, recherche
│       ├── projector.py         # Export de l'index vers TensorFlow Embedding Projector
│       ├── chatbot.py           # Chatbot RAG : chaîne LangChain Faiss + Mistral, interface en ligne de commande
│       ├── api.py               # API REST FastAPI (/ask, /rebuild) + interface web
│       ├── evaluation.py        # Évaluation automatique des réponses avec Ragas
│       └── pipeline.py          # Enchaîne collecte -> nettoyage -> chunks -> vecteurs -> index
├── tests/                       # Tests unitaires (pytest) + tests d'intégration
│   └── api_test.py              #   test fonctionnel de l'API
├── data/                        # Données générées par le pipeline (NON versionné)
│   ├── raw/                     #   réponses brutes de l'API
│   └── processed/               #   events.parquet, chunks.parquet, embeddings.npy, faiss_index/, evaluation/…
├── .venv/                       # Environnement virtuel (local, NON versionné)
├── .env                         # Vos secrets (local, NON versionné) : à créer
├── .env.example                 # Modèle du fichier .env (versionné, sans vraie clé)
├── .gitignore                   # Fichiers exclus du dépôt Git
├── Dockerfile                   # Image de l'API (build en deux étapes, utilisateur non root)
├── compose.yaml                 # Lancement de l'image en une commande (port, .env, volume data/)
├── .dockerignore                # Fichiers exclus de l'image (.env, .venv, data/, notebooks…)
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

### 6. Récupérer et vectoriser les événements

```bash
# Pipeline complet : téléchargement Open Agenda -> nettoyage -> chunks -> vecteurs Mistral -> index Faiss
uv run python -m chatbot_rag_culture.pipeline

# Reconstruire uniquement l'index Faiss à partir des vecteurs existants (aucun appel à Mistral)
uv run python -m chatbot_rag_culture.vectorstore

# Sans appel à Mistral (pas besoin de clé API) : utile pour tester la collecte
uv run python -m chatbot_rag_culture.pipeline --skip-embeddings

# Rejouer le nettoyage sur des données déjà téléchargées (sans réseau)
uv run python -m chatbot_rag_culture.pipeline --skip-embeddings --raw-file data/raw/openagenda_paris_AAAAMMJJ.json
```

Durée indicative : téléchargement en quelques secondes ; vectorisation d'environ 13 000 chunks en
quelques minutes (environ 4 millions de tokens envoyés à `mistral-embed`).
Si la vectorisation est interrompue, relancez la commande : les vecteurs déjà calculés sont en cache
et ne sont ni recalculés ni refacturés.

Le pipeline affiche un **rapport qualité** (aussi enregistré dans `data/processed/quality_report.json`)
indiquant combien d'événements ont été écartés et pourquoi. Le notebook
`02_collecte_et_verification.ipynb` permet ensuite de contrôler les données en détail.

### 7. Discuter avec le chatbot

```bash
uv run python -m chatbot_rag_culture.chatbot
# Avec un profil (recommandations personnalisées) et l'affichage des sources et scores :
uv run python -m chatbot_rag_culture.chatbot --interets "jazz, théâtre" --ages-enfants "6, 9" --budget "gratuit" --sources
```

Depuis Python ou un notebook :

```python
from chatbot_rag_culture.chatbot import ChatSession, CultureChatbot

session = ChatSession(CultureChatbot(), profile={"centres_interet": ["jazz"], "ages_des_enfants": [6, 9]})
reponse = session.ask("Quels concerts ce week-end ?")
print(reponse.answer)    # réponse rédigée
reponse.sources          # événements utilisés, avec leur score de similarité
reponse = session.ask("Et le mois prochain ?")  # la conversation est mémorisée
```

### 8. Lancer l'API REST et l'interface web

```bash
uv run uvicorn chatbot_rag_culture.api:app --port 8000
```

Puis ouvrez **http://127.0.0.1:8000** (interface : question, réponse augmentée, sources, et reconstruction
de la base) ou **http://127.0.0.1:8000/docs** (documentation interactive OpenAPI, pour essayer chaque endpoint).

| Endpoint | Rôle | Réponses possibles |
|---|---|---|
| `GET /` | Interface web | 200 |
| `GET /health` | État du service et nombre de vecteurs chargés | 200 (`ok` ou `degraded`) |
| `POST /ask` | Question -> réponse générée + sources (titre, dates, lieu, lien, score) | 200, 422 requête invalide, 429 trop de requêtes, 503 index absent, 502 erreur Mistral |
| `POST /rebuild` | Reconstruit la base vectorielle en arrière-plan (protégé) | 202 lancé, 401 clé invalide, 403 désactivé, 409 déjà en cours, 422 |
| `GET /rebuild/status` | Avancement de la reconstruction (`running`, `succeeded`, `failed`) | 200 |

```bash
# Poser une question (profil facultatif, historique facultatif pour les relances)
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Des concerts de jazz ce week-end ?", "profile": {"budget": "moins de 20 €"}}'

# Reconstruire l'index à partir des vecteurs existants (rapide, aucun appel à Mistral)
curl -X POST http://127.0.0.1:8000/rebuild -H "X-API-Key: <ADMIN_API_KEY>"
# Recollecter Open Agenda + vectoriser les nouveaux événements + reconstruire l'index
curl -X POST http://127.0.0.1:8000/rebuild -H "X-API-Key: <ADMIN_API_KEY>" \
  -H "Content-Type: application/json" -d '{"refresh_data": true}'
```

**Sécurité.** `/rebuild` coûte du temps de calcul (et des crédits Mistral avec `refresh_data`) : il exige
l'en-tête `X-API-Key`, comparé à la variable `ADMIN_API_KEY` du fichier `.env` (comparaison à temps constant).
Sans `ADMIN_API_KEY`, l'endpoint est **désactivé**. Générez une clé avec
`python -c "import secrets; print(secrets.token_urlsafe(32))"`. `/ask` est limité à 30 questions par minute
et par adresse IP (`ASK_RATE_LIMIT`, 0 pour désactiver). Les messages d'erreur ne révèlent aucun détail
interne (détails dans les logs du serveur). Pour une exposition publique, placez en plus l'API derrière
HTTPS (reverse proxy) : la clé circule dans un en-tête.

**Performances.** Le chatbot (index Faiss en mémoire, clients Mistral, chaîne LangChain) est chargé **une
seule fois** au démarrage, pas à chaque requête. Les questions identiques du même jour sont servies depuis
un **cache** (10 minutes, réponse en quelques millisecondes au lieu de 3 à 8 s). La reconstruction tourne
en arrière-plan : l'API continue de répondre avec l'ancien index, puis bascule **à chaud** sur le nouveau,
sans redémarrage. Si l'index est absent au démarrage, l'API démarre quand même (`/health` : `degraded`,
`/ask` : 503) et `/rebuild` permet de le créer.

### 9. Évaluer la qualité des réponses (Ragas)

```bash
uv run python -m chatbot_rag_culture.evaluation            # 8 questions ciblées + 6 ouvertes, ~2 min
uv run python -m chatbot_rag_culture.evaluation --targeted 20 --judge mistral-large-latest
```

Voir la section [Évaluation](#évaluation-ragas) pour les métriques et les résultats.

### 10. Lancer les tests

```bash
# Tests unitaires : rapides, sans réseau ni clé API
uv run pytest

# Tests d'intégration : appellent réellement Open Agenda (et Mistral si la clé est configurée)
uv run pytest -m integration
```

Le **test fonctionnel de l'API** (`tests/api_test.py`) vérifie chaque endpoint avec un faux chatbot
(réponses, cache, historique, 12 cas de requêtes invalides, erreur Mistral sans fuite d'information, limite
de débit, clé d'administration absente / fausse / non configurée, reconstruction réussie, en échec, déjà en
cours, démarrage sans index), puis avec le vrai chatbot dans `-m integration`.

Les **scénarios d'interaction** avec le vrai chatbot (`tests/test_chatbot_scenarios.py`, inclus dans
`-m integration`, environ 2 minutes) testent : recherche simple, dates relatives (« ce week-end »), relance
(« et le mois prochain ? »), profil famille, événements passés, salutation, questions hors sujet, tentatives
d'injection, question en anglais, demande introuvable, langage familier. La qualité des réponses
(pertinence, fidélité aux sources, rédaction) y est notée de 1 à 5 par un modèle juge (`mistral-large`).

Les tests d'intégration vérifient aussi la base vectorielle : index complet et cohérent, pertinence des
recherches via LangChain, filtre « à venir », rappel de HNSW par rapport à la recherche exacte, et vitesse.
Ils vérifient également les vecteurs produits par le pipeline (étape 6) :
un vecteur par chunk, vecteurs valides et alignés sur les bons textes, et **pertinence de la
recherche** (pour « concert de jazz », au moins 7 des 10 événements les plus proches doivent parler de jazz).
Ces tests sont ignorés tant que le pipeline n'a pas été lancé avec la vectorisation.

### En cas de problème

| Symptôme | Cause probable / solution |
|---|---|
| `RuntimeError: Clé API Mistral introuvable` | Le fichier `.env` manque ou ne contient pas `MISTRAL_API_KEY` (étape 3). |
| `ModuleNotFoundError` dans un notebook | Le notebook n'utilise pas le noyau du projet : refaites l'étape 4 et sélectionnez **Python (chatbot-rag-culture)**. |
| `DeprecationWarning: langchain-community is being sunset` | Simple avertissement, sans conséquence : voir la note ci-dessous. |
| `FileNotFoundError: ... events.parquet` dans le notebook 02 | Lancez d'abord le pipeline (étape 6). |
| Erreur 401 pendant la vectorisation | Clé API Mistral invalide : vérifiez `.env`. |
| `/rebuild` renvoie 403 | `ADMIN_API_KEY` n'est pas défini dans `.env` : ajoutez-le et redémarrez l'API. |
| `/ask` renvoie 503 | Index Faiss absent : lancez le pipeline (étape 6) ou `POST /rebuild`. |

## Lancer avec Docker

L'image contient l'**API REST** (FastAPI + Faiss + Mistral) et son interface web. Seul Docker est
nécessaire (Docker Desktop sous Windows / macOS), pas Python.

**Ce qui n'est pas dans l'image, et pourquoi :**
- **La clé Mistral** (et `ADMIN_API_KEY`) : fournie au lancement par `--env-file .env`. Une image ne doit
  jamais contenir de secret.
- **Les données** (index Faiss, ~100 Mo, régénérables) : dossier `data/` monté comme volume sur
  `/app/data`. Le même index sert en local et dans le conteneur, et `/rebuild` l'écrit dans ce dossier.
- **Les notebooks, Jupyter, torch et Ragas** : inutiles pour l'API. Ils sont dans des groupes de
  dépendances (`notebooks`, `evaluation`) installés en local mais pas dans l'image : celle-ci fait environ
  750 Mo (1 Go avec Ragas seul, davantage avec torch).

### 1. Préparer

```bash
cp .env.example .env      # puis renseignez MISTRAL_API_KEY et ADMIN_API_KEY (voir étape 3 et 8)
```

L'index Faiss doit exister dans `data/processed/faiss_index/`. Deux cas :
- vous avez déjà lancé le pipeline en local (étape 6) : rien à faire ;
- sinon, démarrez le conteneur, puis créez l'index avec `POST /rebuild` et `{"refresh_data": true}` (voir
  plus bas). La collecte et la vectorisation de quelque 13 000 textes prennent plusieurs minutes et
  consomment des crédits Mistral. Les reconstructions suivantes réutilisent le cache des vecteurs.

### 2. Construire et lancer

Avec Docker Compose (le plus simple) :

```bash
docker compose up --build -d     # construit l'image et lance l'API en arrière-plan
docker compose logs -f           # suivre les logs (Ctrl+C pour quitter)
docker compose down              # arrêter
```

Ou avec les commandes Docker classiques :

```bash
docker build -t chatbot-rag-culture .

# macOS / Linux / Git Bash
docker run -d --name chatbot -p 8000:8000 --env-file .env -v "$(pwd)/data:/app/data" chatbot-rag-culture
# Windows PowerShell
docker run -d --name chatbot -p 8000:8000 --env-file .env -v "${PWD}/data:/app/data" chatbot-rag-culture

docker logs -f chatbot           # logs
docker stop chatbot; docker rm chatbot
```

Le premier build prend quelques minutes, puis les builds suivants réutilisent les couches de dépendances
tant que `pyproject.toml` et `uv.lock` ne changent pas. Au démarrage, le conteneur charge l'index en
quelques secondes. `docker ps` affiche ensuite l'état `healthy` : Docker interroge `/health` toutes les
30 secondes.

### 3. Tester

Ouvrez **http://localhost:8000** (interface web) ou **http://localhost:8000/docs** (documentation interactive :
bouton « Try it out » sur chaque endpoint).

En ligne de commande (macOS / Linux / Git Bash) :

```bash
# État du service : "status": "ok" et le nombre de vecteurs chargés
curl http://localhost:8000/health

# Question simple
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Quels concerts de jazz cette semaine ?"}'

# Question avec profil et relance (historique de la conversation)
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{
  "question": "Et le week-end prochain ?",
  "history": [{"role": "user", "content": "Une sortie pour mes enfants ce week-end ?"},
              {"role": "assistant", "content": "Je vous propose ..."}],
  "profile": {"avec_enfants": true, "ages_des_enfants": [6, 9], "budget": "gratuit"}
}'

# Erreur attendue : question vide -> 422
curl -i -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": ""}'

# Reconstruction de l'index (clé d'administration requise) -> 202, puis suivi
curl -X POST http://localhost:8000/rebuild -H "X-API-Key: <votre ADMIN_API_KEY>"
curl http://localhost:8000/rebuild/status
# Sans clé -> 401
curl -i -X POST http://localhost:8000/rebuild
```

Sous **Windows PowerShell**, `curl` désigne une autre commande : utilisez `Invoke-RestMethod`.

```powershell
Invoke-RestMethod http://localhost:8000/health

$body = @{ question = "Quels concerts de jazz cette semaine ?" } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post http://localhost:8000/ask -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body))
$r.answer
$r.sources | Format-Table title, dates, score

Invoke-RestMethod -Method Post http://localhost:8000/rebuild -Headers @{ "X-API-Key" = "<votre ADMIN_API_KEY>" }
Invoke-RestMethod http://localhost:8000/rebuild/status
```

Pour lancer le **test fonctionnel** contre le conteneur, faites-le depuis l'environnement local
(`uv run pytest tests/api_test.py`) : les tests ne sont pas copiés dans l'image.

**Sécurité du conteneur** : l'API tourne avec un utilisateur sans privilèges (`app`), l'image ne contient
ni `.env` ni données, et un seul port est exposé. L'API tourne en un seul processus, parce que le
chatbot, le cache et l'état de `/rebuild` sont en mémoire. Pour monter en charge, il faudrait plusieurs
conteneurs derrière un répartiteur de charge, avec un cache partagé.

| Problème | Solution |
|---|---|
| `/health` : `degraded`, `/ask` : 503 | Index absent : le volume `data/` n'est pas monté ou est vide. Vérifiez `-v`, ou lancez `POST /rebuild` avec `{"refresh_data": true}`. |
| `/rebuild` : 403 | `ADMIN_API_KEY` vide dans `.env` : renseignez-la puis relancez le conteneur. |
| `/ask` : 502 | Clé Mistral invalide ou crédits épuisés : voir `docker logs`. |
| `port is already allocated` | Le port 8000 est pris : utilisez `-p 8080:8000`, puis http://localhost:8080. |

## Données : source, filtres et nettoyage

**Source.** Jeu de données public [« Événements publics OpenAgenda »](https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/),
mis à jour quotidiennement et accessible sans clé API.

**Filtre de localisation : Paris intra-muros.** Les saisies d'Open Agenda sont hétérogènes (« PARIS », « Paris 20ème »,
« 75018 Paris »…) et parfois incohérentes (ville « Paris » avec des coordonnées dans la Somme, code postal 75020
pour une adresse à Bagnolet). Un événement est retenu si :
- **la ville est Paris**, ou bien le code postal commence par 75 et la ville est absente ou l'adresse mentionne Paris ;
- **et** ses coordonnées GPS sont dans Paris (bois de Boulogne et de Vincennes inclus).

**Filtre de période.** On garde les événements dont la dernière date est postérieure à aujourd'hui moins 1 an :
un an d'historique, plus tous les événements en cours et à venir. Les dates aberrantes sont écartées :
début dans plus de 3 ans (date bidon « 01/01/2032 »), ou fin dans plus de 10 ans (« an 2503 »).

**Données manquantes ou incorrectes.**

| Problème | Traitement |
|---|---|
| Sans identifiant, sans titre, dates absentes ou début > fin | Événement écarté |
| Identifiant en double | On garde la version la plus récente |
| Description absente | Événement conservé (titre, dates et lieu restent utiles) |
| HTML, Markdown, entités (`&nbsp;`) dans les textes | Convertis en texte brut |
| Coordonnées hors bornes, âges incohérents (min > max) | Valeur remplacée par une valeur manquante |
| Statut et format en JSON multilingue | Libellé français extrait (« Annulé », « En ligne »…) |

**Structuration pour la base vectorielle.** Chaque événement donne un texte qui commence par un en-tête
(titre, dates, lieu, mots-clés, tarifs, âge, statut), suivi de la description. Les descriptions longues sont
découpées en chunks d'environ 1 500 caractères, et chaque chunk reprend l'en-tête : un passage retrouvé seul
reste compréhensible. Les chunks sont vectorisés avec `mistral-embed` (vecteurs de dimension 1024).

**Point de vigilance : tous les événements ne sont pas culturels.** Environ 19 % des événements parisiens
viennent de l'agenda « Mes événements France Travail » (recrutement, ateliers emploi). Ils sont conservés pour
l'instant ; la colonne `source_agenda` permet de les exclure.

## Base vectorielle (Faiss + LangChain)

**Contenu.** Chaque chunk est stocké comme un `Document` LangChain : le texte vectorisé (en-tête et description)
et les métadonnées de l'événement (identifiant, titre, description complète, dates en ISO et en horodatage,
lieu, adresse, code postal, coordonnées, mots-clés, tarifs, âges, statut, format, URL, agenda source).
L'index est enregistré dans `data/processed/faiss_index/` (`index.faiss`, `index.pkl`, `index_info.json`).

**Algorithme : HNSW** (`IndexHNSWFlat`, M=64, efConstruction=200, efSearch=64), sur des vecteurs normalisés
en produit scalaire, c'est-à-dire en similarité cosinus. Mesuré sur les vrais vecteurs (notebook 03) :

| Index | Latence / requête | Rappel@10 |
|---|---|---|
| Flat (recherche exacte) | ≈ 7 ms | 100 % |
| **HNSW efSearch=64 (retenu)** | **≈ 0,5 ms** | **≈ 100 %** |
| IVF128 nprobe=16 | ≈ 0,8 ms | ≈ 97 % |

**Recherche.** `search_events(store, "concert de jazz", k=5, date_from=maintenant)` renvoie les événements les
plus proches. Chaque événement n'apparaît qu'une fois, et un filtre de dates optionnel est disponible.
Le temps de réponse est dominé par la vectorisation de la question par Mistral (≈ 200 ms).

**Vérifications** (`check_index`, exécutée à chaque construction) : nombre de vecteurs, présence de chaque chunk
et de chaque événement, métadonnées, vecteurs stockés identiques aux vecteurs calculés, et auto-recherche
(chaque vecteur doit se retrouver lui-même). C'est ce contrôle qui a conduit à choisir M=64 plutôt que 32.

**Visualiser la base.** Faiss n'a pas d'interface graphique ; on peut explorer l'index avec
[TensorFlow Embedding Projector](https://projector.tensorflow.org) (vue 2D/3D en PCA, t-SNE ou UMAP) :

```bash
uv run python -m chatbot_rag_culture.projector        # échantillon de 5 000 événements (~38 Mo)
uv run python -m chatbot_rag_culture.projector --all  # tous les événements (~90 Mo, plus lent)
```

Ouvrez ensuite le site, cliquez sur **Load**, chargez `data/processed/projector/vectors.tsv` (étape 1) puis
`metadata.tsv` (étape 2). Dans le panneau de gauche, « Color by » permet de colorer les points par période,
agenda source, mot-clé ou arrondissement.

> L'index stocke ses documents au format pickle (format LangChain) : ne chargez jamais un index venant d'une
> source inconnue.

## Chatbot (RAG)

Chaîne LangChain (LCEL) en trois étapes :

1. **Analyse de la question** (`mistral-small`, sortie JSON validée par Pydantic) : intention (recherche
   d'événements, conversation, hors sujet), requête de recherche reformulée, période et langue. Elle tient compte
   des 3 derniers échanges (relances) et du profil. Les repères de dates (« ce week-end », « le mois
   prochain »…) sont **calculés en Python** et fournis au modèle, qui se trompait sur ces calculs.
2. **Recherche Faiss** : similarité cosinus, et seuls les résultats au-dessus de 0,70 et à moins de 0,06 du
   meilleur score sont gardés. Le filtre porte sur les **séances réelles** de chaque événement (un événement
   « les mercredis » n'est pas proposé pour un samedi). Par défaut, seuls les événements à venir sont proposés.
   Si le profil donne l'**âge des enfants**, les événements dont la tranche d'âge exclut un enfant sont
   écartés en Python (le modèle de rédaction ne respectait pas toujours cette consigne).
   Une période « aujourd'hui seulement » que l'utilisateur n'a pas demandée (le modèle d'analyse lisait
   parfois « Où voir… ? » comme « aujourd'hui ») est annulée : problème détecté par l'évaluation Ragas.
3. **Rédaction** (`mistral-medium`) : la réponse est fondée uniquement sur les événements retrouvés (titre,
   séances, lieu, tarif, lien), en respectant le profil (âge des enfants, budget). Les sources sont renvoyées
   avec leur score.

**Pourquoi une étape d'analyse ?** Avec `mistral-embed`, une question hors sujet (« match du PSG ce soir » :
0,76) obtient un score proche de celui d'une vraie question (« cinéma en plein air » : 0,74). Un seuil de
similarité ne suffit donc pas à la filtrer.

**Garde-fous** : réponse fixe pour les questions hors sujet et quand aucun événement n'est trouvé (aucun
risque d'invention) ; les données et messages sont traités comme des données, pas des instructions ;
« Tarif non communiqué » plutôt qu'un prix déduit ; détection des titres d'événements inventés
(`unknown_titles`).

**Limites** : le modèle n'est pas déterministe : un scénario peut échouer ponctuellement (le plus fragile est
le profil famille, selon les événements du week-end et la requête formulée par le modèle d'analyse) ; les
tarifs sont du texte libre (pas de filtrage strict par budget) ; un âge écrit seulement dans la description
(« Cité des bébés ») n'est pas filtré ; la proximité géographique n'est pas calculée.

## Évaluation (Ragas)

`chatbot_rag_culture.evaluation` interroge le vrai chatbot puis calcule avec **Ragas** quatre métriques
(entre 0 et 1), évaluées par un modèle Mistral :

| Métrique Ragas | Ce qu'elle mesure | Question posée |
|---|---|---|
| `faithfulness` | **Fidélité au contexte** : part des affirmations de la réponse justifiées par les événements retrouvés | Le chatbot invente-t-il ? |
| `answer_relevancy` | **Pertinence** : la réponse traite-t-elle la question (questions régénérées depuis la réponse, comparées par embeddings) | Répond-il à la question ? |
| `context_recall` | **Couverture documentaire** : part de la réponse de référence présente dans les événements retrouvés | La recherche Faiss ramène-t-elle le bon événement ? |
| `llm_context_precision_without_reference` | **Précision du contexte** : part des événements retrouvés réellement utiles, selon leur rang | La recherche ramène-t-elle du bruit ? |

**Jeu d'évaluation.** 8 questions **ciblées**, générées à partir d'événements à venir tirés au hasard dans
l'index (graine fixe) : `mistral-small` écrit la question qu'un habitant poserait, sans citer le titre ; la
référence (titre, dates, lieu) vient des métadonnées, donc elle est exacte. 6 questions **ouvertes** écrites à
la main (sans réponse unique, donc sans `context_recall`). Le taux d'**événement attendu retrouvé** dans les
sources est aussi calculé.

**Résultats** (12 décembre 2026, juge `mistral-medium`, 14 questions) :

| Métrique | Avant correction | Après correction |
|---|---|---|
| Fidélité (`faithfulness`) | 0,89 | 0,89 |
| Pertinence (`answer_relevancy`) | 0,78 | 0,78 |
| Couverture documentaire (`context_recall`) | 0,57 | **0,75** |
| Précision du contexte | 0,58 | 0,37 |
| Événement attendu retrouvé | 50 % | **75 %** |

La première évaluation a révélé que des questions sans date (« Où voir l'exposition… au Jeu de Paume ? »)
étaient limitées au jour même : la correction (voir [Chatbot](#chatbot-rag)) a fait passer la couverture
documentaire de 0,57 à 0,75. La **précision du contexte** est la métrique la plus basse : jusqu'à 8
événements sont transmis au modèle, qui n'en retient que 2 à 5 (règle volontaire : le modèle choisit
les plus adaptés). Elle varie aussi beaucoup d'une exécution à l'autre (0,58 puis 0,37 sur des contextes
comparables). Les résultats détaillés sont écrits dans `data/processed/evaluation/` (`ragas_details.csv`,
`ragas_summary.json`).

**Précautions.** Le juge par défaut (`mistral-medium`) est aussi le modèle qui rédige les réponses : il
peut être indulgent avec lui-même. `--judge mistral-large-latest` donne un avis plus indépendant, mais
environ 15 fois plus lentement. Les scores d'un LLM juge varient d'une exécution à l'autre : comparez des
moyennes sur plusieurs questions, pas des scores isolés. Le test `tests/test_evaluation.py` (intégration)
vérifie des seuils minimaux (fidélité ≥ 0,75, pertinence ≥ 0,5, couverture ≥ 0,5, précision ≥ 0,3).

**Compatibilité.** Ragas 0.4 et `langchain-mistralai` : quand Ragas demande plusieurs générations
(`answer_relevancy`), LangChain additionne les compteurs de jetons de Mistral, dont certains sont des
dictionnaires (`TypeError`). La classe `RagasChatMistral` corrige ce calcul. Un nouveau client Mistral est
créé à chaque évaluation (sinon : « Event loop is closed »).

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
uv add <paquet>                       # dépendance de l'API (incluse dans l'image Docker)
uv add --group notebooks <paquet>     # notebooks uniquement (groupes : dev, notebooks, evaluation)
uv export --format requirements-txt --no-hashes --no-emit-project --no-header --emit-index-url -o requirements.txt
```
