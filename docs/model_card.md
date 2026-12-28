---
language: fr
license: mit
library_name: lightgbm
pipeline_tag: tabular-classification
tags:
  - order-book
  - market-microstructure
  - bitcoin
  - lightgbm
---

# Model Card — LOB Predictor BTCUSDT

> **Modèle académique, non exploitable pour le trading.** Ses probabilités sont actuellement
> moins fiables que des probabilités uniformes (voir [Évaluation](#évaluation)).

## Description

| | |
|:---|:---|
| Modèle | LightGBM (GBDT), classification multiclasse |
| Classes | `0 = DOWN`, `1 = NEUTRAL`, `2 = UP` |
| Horizon | 50 snapshots, soit environ 5 secondes à 100 ms |
| Entrée | 26 features de microstructure normalisées |
| Fichiers | `lgbm_model.txt` (modèle), `lgbm_model.json` (métadonnées) |
| Code | https://github.com/mihaelnas/BTC-ANALYSIS-IA |

## Usage prévu

Étudier le pouvoir prédictif du carnet d'ordres et illustrer un pipeline MLOps.

**Hors périmètre** : trading, gestion de portefeuille, autres paires ou marchés, autres horizons.

## Données

- Carnet d'ordres BTCUSDT Spot (Binance, flux WebSocket à 100 ms), 20 niveaux bid/ask
- Évaluation : 75 404 lignes d'entraînement et 18 851 lignes de test
- La période de collecte n'est pas documentée

## Préparation

1. Calcul des features de microstructure
2. Étiquetage avec un seuil adaptatif (cible : environ 40 % de `NEUTRAL`)
3. Normalisation z-score glissante (fenêtre de 5000, au moins 500 observations)

## Features

| Catégorie | Features | Nombre |
|:---|:---|---:|
| Prix | spread, spread relatif, déviation du microprice | 3 |
| Déséquilibre | OBI aux niveaux 1, 3, 5, 10, 20 et OBI pondéré | 6 |
| Flux | OFI aux niveaux 1 à 5 et OFI total | 6 |
| Profondeur | bid, ask, totale, pression du carnet | 4 |
| VWAP | bid, ask | 2 |
| Rendements | log-returns à 1, 5, 10, 50 snapshots | 4 |
| Volatilité | volatilité glissante du spread | 1 |

Les plus importantes (gain) : `return_50` (10,1 %), `spread` (9,4 %), `vwap_bid` (8,8 %),
`relative_spread` (8,4 %), `spread_volatility` (7,7 %).

## Évaluation

Validation temporelle sans mélange, sur **un seul fold**.

| Métrique | Modèle | Référence uniforme (1/3) | Lecture |
|:---|---:|---:|:---|
| Log-loss (plus bas = mieux) | 1,226 | 1,099 | moins bon |
| Brier (plus bas = mieux) | 0,730 | 0,667 | moins bon |
| Accuracy | 0,414 | 0,333 | meilleur |
| F1 macro | 0,410 | environ 0,333 | meilleur |

F1 par classe : `DOWN` 0,456, `NEUTRAL` 0,310, `UP` 0,463.

Le modèle classe un peu mieux que le hasard, mais ses probabilités sont mal calibrées.
La « confiance » affichée ne doit pas être lue comme une probabilité de réussite.

## Limites

- Un seul fold : la stabilité des résultats dans le temps n'est pas mesurée
- L'arrêt anticipé utilise le fold de test : les métriques sont probablement optimistes
- Le seuil des labels est calibré sur tout le jeu de données (fuite d'information légère)
- Le modèle sauvegardé est réentraîné sur toutes les données, sans arrêt anticipé :
  il n'est pas identique au modèle évalué
- Frais, latence et slippage non modélisés
- Sensible aux changements de régime de marché (drift)

## Pistes d'amélioration

Collecter plusieurs jours de données, évaluer sur plusieurs folds, séparer un jeu de
validation pour l'arrêt anticipé, puis calibrer les probabilités.

## Utilisation

Depuis le dépôt GitHub du projet, après `pip install -r requirements.txt huggingface_hub` :

```python
import pandas as pd
from huggingface_hub import hf_hub_download

from src.models.inference import load_model, predict

REPO_ID = "<utilisateur>/lob-predictor-btcusdt"
model_file = hf_hub_download(REPO_ID, "lgbm_model.txt")
hf_hub_download(REPO_ID, "lgbm_model.json")

model = load_model(model_file)
snapshots = pd.read_parquet("data/raw/ob_exemple.parquet")  # au moins 500 lignes
print(predict(snapshots, model).tail())
```
