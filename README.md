# LOB Predictor — BTCUSDT Order Book Price Prediction

> **Prédiction probabiliste du mouvement de prix à court terme à partir de la microstructure du carnet d'ordres**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Description

Ce projet évalue le pouvoir prédictif de la microstructure du carnet d'ordres (*Limit Order Book*) quant à la direction du prix du BTCUSDT à très court terme, soit un horizon d'environ cinq secondes. Trois issues sont distinguées : `DOWN`, `NEUTRAL` et `UP`.

**Ce projet est à vocation exclusivement académique.** Il ne saurait constituer un système de trading : les coûts de transaction et la latence n'y sont pas modélisés.

---

## Liens

| Ressource | Adresse |
|:---|:---|
| Démo (Space Hugging Face) | https://huggingface.co/spaces/Angloma/btc-lob-predictor |
| API (Render) | https://btc-analysis-ia.onrender.com/docs |
| Modèle (Model Hub) | https://huggingface.co/Angloma/lob-predictor-btcusdt |
| Documentation d'architecture | [docs/architecture.md](docs/architecture.md) |
| Model Card (performances et limites) | [docs/model_card.md](docs/model_card.md) |

![Architecture du LOB Predictor BTCUSDT](docs/architecture.png)

## Sommaire

### Guide pas à pas

1. [Installation](#1-installation)
2. [Collecte des données](#2-collecte-des-données)
3. [Calcul des features](#3-calcul-des-features)
4. [Entraînement du modèle](#4-entraînement-du-modèle)
5. [Évaluation](#5-évaluation)
6. [Détection de drift](#6-détection-de-drift)
7. [Application Gradio](#7-application-gradio)
8. [API de prédiction](#8-api-de-prédiction)
9. [Docker et CI/CD](#9-docker-et-cicd)
10. [Orchestration](#10-orchestration)
11. [Publication](#11-publication)

### Références

- [Architecture du projet](#architecture-du-projet)
- [Exécution des tests](#exécution-des-tests)
- [Caractéristiques de microstructure](#caractéristiques-de-microstructure)
- [Dépannage](#dépannage)
- [Limites](#limites)

> Si vous souhaitez uniquement éprouver le modèle, la démonstration en ligne ne requiert aucune installation.

---

## Test rapide (pour l'évaluation)

**Sans installation** : ouvrez la [démonstration](https://huggingface.co/spaces/Angloma/btc-lob-predictor),
attendez la mention « Prêt », puis cliquez sur **Tester avec l'exemple**.

**En local** : après avoir cloné le projet et activé un environnement virtuel, exécutez les commandes
suivantes. Le modèle est téléchargé automatiquement depuis le Model Hub.

```bash
pip install -r requirements.txt
python scripts/try_model.py
```

Le fichier `examples/sample_orderbook.parquet` contient 1 000 instantanés réels du carnet d'ordres.

---

## 1. Installation

Vous devez disposer de Python 3.11 (ou d'une version ultérieure), de Git et d'une connexion à Internet.

```bash
# Cloner le projet et se placer dans le répertoire
git clone https://github.com/mihaelnas/BTC-ANALYSIS-IA.git
cd BTC-ANALYSIS-IA

# Créer puis activer un environnement virtuel
python3 -m venv .venv
source .venv/bin/activate

# Installer les dépendances d'exécution
pip install -r requirements.txt

# (Facultatif) Ajouter les outils de développement : pytest et ruff
pip install -r requirements-dev.txt
```

La ligne de commande unifiée `main.py` (ou `scripts/cli.py`) dispose d'une aide intégrée :

```bash
# Guide général et liste des commandes
python main.py help

# Aide détaillée sur une commande
python main.py help collect
python main.py help train
```

## 2. Collecte des données

La commande `collect` recueille les instantanés du carnet d'ordres BTCUSDT par le WebSocket de Binance (toutes les 100 ms) et les enregistre au format Parquet dans `data/raw/`.

```bash
# Collecte standard (60 secondes par défaut)
python main.py collect

# Collecte de 5 minutes
python main.py collect --duration 300

# Collecte de 3 heures, en vue d'un entraînement
python main.py collect --duration 10800

# Essai de connexion, sans sauvegarde
python main.py collect --dry-run --duration 30

# Choix de la profondeur et du dossier de sortie
python main.py collect --n-levels 20 --output-dir data/raw
```

Il convient de conserver 20 niveaux de profondeur, le modèle publié les exigeant tous.

## 3. Calcul des features

Cette étape calcule les caractéristiques de microstructure, attribue les étiquettes adaptatives, puis applique une normalisation z-score glissante.

```bash
python main.py features
```

Le résultat est enregistré dans `data/processed/features_labeled.parquet`.

## 4. Entraînement du modèle

Le modèle LightGBM est entraîné selon une validation temporelle (*walk-forward*).

```bash
# Entraînement standard
python main.py train

# Optimisation des hyperparamètres avec Optuna (50 essais)
python main.py train --optimize --n-trials 50

# Essai rapide sur 15 000 lignes
python main.py train --sample-size 15000

# Validation sans sauvegarde du modèle
python main.py train --validate-only
```

Les fichiers `lgbm_model.txt` et `lgbm_model.json` sont produits dans `data/models/`. Ils ne sont pas versionnés par Git.

## 5. Évaluation

Les performances du modèle sont comparées à des références : Random, Prior, Momentum et OBI.

```bash
# Évaluation simple
python main.py evaluate

# Comparaison aux références et sauvegarde des graphiques
python main.py evaluate --with-baselines --save-plots

# Mise à jour du rapport docs/report.md
python main.py evaluate --with-baselines --generate-report
```

Les graphiques sont enregistrés dans `data/models/plots/`.

## 6. Détection de drift

La stabilité des variables est examinée au moyen du test de Kolmogorov-Smirnov et du *Population Stability Index* (PSI).

```bash
# Détection standard
python main.py drift-check

# Choix du dossier des rapports
python main.py drift-check --output data/monitoring
```

La synthèse est enregistrée dans `data/monitoring/drift_summary_*.csv`.

## 7. Application Gradio

```bash
# Lancement local, sur http://localhost:7860
python main.py serve

# Lancement sur un autre port
python main.py serve --server-port 7861

# Création d'un lien public temporaire
python main.py serve --share
```

En l'absence de modèle local, il peut être téléchargé depuis le Model Hub :

```bash
export HF_MODEL_REPO=Angloma/lob-predictor-btcusdt
python main.py serve
```

## 8. API de prédiction

```bash
uvicorn src.api.server:app --port 8000
```

| Endpoint | Rôle |
|:---|:---|
| `GET /health` | État du service et présence du modèle |
| `POST /predict` | Probabilités à partir de snapshots bruts (au moins 500) |

Documentation interactive : http://localhost:8000/docs

Voici un exemple d'appel à l'API en ligne, à exécuter après une collecte :

```python
import glob, os
import httpx, pandas as pd

latest = max(glob.glob("data/raw/**/*.parquet", recursive=True), key=os.path.getmtime)
rows = pd.read_parquet(latest).head(600).to_dict("records")
response = httpx.post(
    "https://btc-analysis-ia.onrender.com/predict",
    json={"snapshots": rows, "limit": 3},
    timeout=180,
)
print(response.status_code, response.json())
```

Pour 600 instantanés, la réponse comporte 51 prédictions, les premiers servant à l'amorçage des calculs.
L'hébergement gratuit étant mis en veille après une période d'inactivité, le premier appel peut être lent.

![Endpoint API](docs/Endpoint-API.png)

## 9. Docker et CI/CD

```bash
# Construire l'image
docker compose build

# Démarrer l'application (port 7860) et l'API (port 8000)
docker compose up serve api

# Exécuter une étape du pipeline
docker compose --profile pipeline run --rm collect

# Arrêter les services
docker compose down
```

Chaque Pull Request lance ruff, pytest et le build Docker. Chaque merge sur `master`
publie l'image `ghcr.io/mihaelnas/btc-analysis-ia`.

## 10. Orchestration

```bash
pip install prefect
python flows/pipeline.py
```

Le flow est déclenché manuellement. Par défaut, il collecte 30 secondes de données sans réentraîner le modèle.

## 11. Publication

Cette étape est réservée aux mainteneurs disposant d'un compte Hugging Face et d'un jeton d'accès en écriture.

```bash
hf auth login
export HF_USER=votre-nom
python scripts/publish_model.py --repo-id $HF_USER/lob-predictor-btcusdt
python scripts/publish_static_space.py --model-repo $HF_USER/lob-predictor-btcusdt \
    --space-id $HF_USER/btc-lob-predictor
```

La démo est un Space statique : Python s'exécute dans le navigateur avec Pyodide.
L'API est hébergée sur Render avec ces réglages :

| Réglage | Valeur |
|:---|:---|
| Build | `pip install -r requirements.txt` |
| Start | `uvicorn src.api.server:app --host 0.0.0.0 --port $PORT` |
| Variable | `HF_MODEL_REPO=Angloma/lob-predictor-btcusdt` |

---

## Architecture du projet

```text
BTC-ANALYSIS-IA/
├── main.py                      # Point d'entrée principal de la CLI
├── config/settings.py           # Configuration centralisée (pydantic-settings)
├── src/
│   ├── api/                     # API FastAPI
│   ├── data/                    # Collecte WebSocket Binance et stockage Parquet
│   ├── features/                # Feature engineering (OBI, OFI, microprice, labels)
│   ├── models/                  # LightGBM, références, évaluation, inférence
│   ├── monitoring/              # Détection de drift (test KS et PSI)
│   ├── deployment/              # Application Gradio (app.py)
│   └── utils/                   # Interface de la CLI (cli_ui.py)
├── space_static/                # Démonstration Hugging Face (Pyodide)
├── space/                       # Variante Gradio (nécessite ZeroGPU)
├── flows/                       # Flow Prefect
├── scripts/
│   ├── cli.py                   # Orchestrateur de la CLI
│   ├── collect_data.py          # Collecte
│   ├── run_pipeline.py          # Calcul des features
│   ├── train_model.py           # Entraînement
│   ├── evaluate_model.py        # Évaluation
│   ├── publish_model.py         # Publication sur le Model Hub
│   ├── publish_static_space.py  # Publication du Space statique
│   └── publish_space.py         # Publication de la variante Gradio
├── notebooks/                   # Exploration et analyses
├── data/                        # Données brutes, traitées et modèles
├── docs/                        # Rapport, Model Card et architecture
└── tests/                       # Tests unitaires (pytest)
```

---

## Exécution des tests

```bash
# Contrôle de la qualité du code
ruff check .

# Ensemble des tests unitaires
pytest -v

# Modules particuliers
pytest tests/test_cli.py -v
pytest tests/test_collector.py -v
pytest tests/test_storage.py -v
pytest tests/test_order_book.py -v
pytest tests/test_features.py -v
pytest tests/test_models.py -v
pytest tests/test_inference.py -v
pytest tests/test_api.py -v
pytest tests/test_static_space.py -v
```

---

## Caractéristiques de microstructure

Le modèle exploite 26 caractéristiques normalisées.

| Feature | Description |
|:---|:---|
| **OBI** (Order Book Imbalance) | Déséquilibre bid/ask à plusieurs profondeurs |
| **OFI** (Order Flow Imbalance) | Flux temporel des ordres d'achat et de vente |
| **Microprice** | Écart du prix pondéré par les volumes au prix moyen |
| **Spread** | Écart bid-ask, absolu et relatif |
| **Depth** | Profondeur cumulée bid/ask sur 20 niveaux |
| **Book Pressure** | Part de la profondeur bid dans la profondeur totale |
| **VWAP** | Prix moyens pondérés par les volumes |
| **Log Returns** | Rendements sur 1, 5, 10 et 50 snapshots |
| **Spread Volatility** | Volatilité glissante du spread |

## Dépannage

| Problème | Solution |
|:---|:---|
| `ModuleNotFoundError` | Activer l'environnement : `source .venv/bin/activate` |
| `/predict` répond 503 | Entraîner le modèle ou définir `HF_MODEL_REPO` |
| `/predict` répond 422 | Envoyer au moins 500 snapshots avec les 20 niveaux bid/ask |
| La démonstration tarde à démarrer | Patienter : le premier chargement de Python dans le navigateur est plus long |

## Limites

- Projet strictement académique, qui ne constitue pas un système de trading automatisé.
- Évalué sur un seul fold : log-loss et Brier sont moins bons que des probabilités uniformes (voir la [Model Card](docs/model_card.md)).
- Frais, latence réseau et slippage non modélisés.
- Évalué uniquement sur BTCUSDT Spot.

## Licence

MIT
