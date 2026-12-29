# Architecture — LOB Predictor BTCUSDT

![Architecture complète](architecture.png)

## Flux de données et de déploiement

```mermaid
flowchart TD
    B[Binance WebSocket] --> C[collect : Parquet brut]
    C --> F[features : features, labels, z-score]
    F --> T[train : LightGBM + Optuna]
    T --> E[evaluate : métriques]
    F --> D[drift-check : KS, PSI]
    T -->|publish_model.py| H[(Model Hub)]
    H -->|hf_hub_download| I[inference.py]
    H -->|fetch| S[Space statique + Pyodide]
    I --> A[API FastAPI]
    I --> L[App Gradio locale]
```

## Composants

| Composant | Emplacement | Rôle |
|:---|:---|:---|
| Collecte | `src/data/` | Reconstruit le carnet d'ordres et écrit les snapshots |
| Features | `src/features/` | Features de microstructure, labels, normalisation |
| Modèle | `src/models/` | Entraînement, évaluation, inférence |
| Drift | `src/monitoring/` | Tests KS et PSI |
| Démo | `space_static/`, `src/deployment/` | Page du Space et app Gradio locale |
| API | `src/api/` | Prédiction en REST |
| Orchestration | `flows/pipeline.py` | Flow Prefect |
| CI/CD | `.github/workflows/` | Lint, tests, build et publication de l'image |
| Publication | `scripts/publish_*.py` | Envoi vers le Model Hub et le Space |

## Choix d'architecture

- **Même prétraitement** : l'app et l'API passent par `src/models/inference.py` ; le Space
  réutilise les fonctions de `src/features/` dans le navigateur.
- **Modèle hors de Git** : il est versionné sur le Model Hub.
- **Space statique** : hébergement gratuit, LightGBM s'exécute chez le visiteur avec Pyodide.

## État actuel

- Le flow Prefect se lance à la main : pas de planification ni de réentraînement
  déclenché par le drift. L'entraînement n'a lieu qu'avec `do_train=True`.
- Le suivi d'expériences (MLflow) n'est pas intégré.
- Le monitoring Prometheus et Grafana n'est pas encore dans le dépôt.
