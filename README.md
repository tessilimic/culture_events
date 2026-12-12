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
| Collecte | `requests` | API publique Open Agenda (OpenDataSoft), sans clé |
| Manipulation des données | `pandas`, `pyarrow` | Nettoyage, filtres, stockage Parquet |
| Orchestration RAG | `langchain`, `langchain-community` | |
| Base vectorielle | `faiss-cpu` | Version CPU : aucune carte graphique requise |
| Embeddings | `langchain-huggingface`, `sentence-transformers` | Modèles exécutés en local |
| Calcul (embeddings) | `torch` (version CPU) | Les librairies CUDA (plusieurs Go) ne sont pas téléchargées |
| Vecteurs (embeddings) | `mistralai` (`mistral-embed`) | Nécessite une clé API Mistral |
| LLM (chatbot) | `langchain-mistralai` (`mistral-small`, `mistral-medium`) | Nécessite une clé API Mistral |
| Secrets | `python-dotenv` | Lecture de la clé depuis `.env` |
| Notebooks | `jupyter`, `ipykernel` | |
| Tests | `pytest` | |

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
│       └── pipeline.py          # Enchaîne collecte -> nettoyage -> chunks -> vecteurs -> index
├── tests/                       # Tests unitaires (pytest) + tests d'intégration
├── data/                        # Données générées par le pipeline (NON versionné)
│   ├── raw/                     #   réponses brutes de l'API
│   └── processed/               #   events.parquet, chunks.parquet, embeddings.npy, faiss_index/…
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
uv run python -m chatbot_rag_culture.chatbot --interets "jazz, théâtre" --enfants --budget "gratuit" --sources
```

Depuis Python ou un notebook :

```python
from chatbot_rag_culture.chatbot import ChatSession, CultureChatbot

session = ChatSession(CultureChatbot(), profile={"centres_interet": ["jazz"], "avec_enfants": True})
reponse = session.ask("Quels concerts ce week-end ?")
print(reponse.answer)    # réponse rédigée
reponse.sources          # événements utilisés, avec leur score de similarité
reponse = session.ask("Et le mois prochain ?")  # la conversation est mémorisée
```

### 8. Lancer les tests

```bash
# Tests unitaires : rapides, sans réseau ni clé API
uv run pytest

# Tests d'intégration : appellent réellement Open Agenda (et Mistral si la clé est configurée)
uv run pytest -m integration
```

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

**Limites** : le modèle n'est pas déterministe (sur 4 exécutions des 15 scénarios, un test a échoué une fois
sans pouvoir être reproduit) ; les tarifs sont du texte libre (pas de filtrage strict par budget) ; la
proximité géographique n'est pas calculée.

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
