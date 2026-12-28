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
    I --> S[Space Gradio]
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
| Démo | `src/deployment/`, `space/` | Interface Gradio et point d'entrée du Space |
| API | `src/api/` | Prédiction en REST |
| Orchestration | `flows/pipeline.py` | Flow Prefect |
| CI/CD | `.github/workflows/` | Lint, tests, build et publication de l'image |
| Publication | `scripts/publish_*.py` | Envoi vers le Model Hub et le Space |

## Choix d'architecture

- **Un seul prétraitement** : l'app, l'API et le Space passent par `src/models/inference.py`,
  qui normalise les données comme à l'entraînement.
- **Modèle hors de Git** : il est versionné sur le Model Hub.
- **Space sur ZeroGPU** : hébergement gratuit, LightGBM calcule sur CPU.

## État actuel

- Le flow Prefect se lance à la main : pas de planification ni de réentraînement
  déclenché par le drift. L'entraînement n'a lieu qu'avec `do_train=True`.
- Le suivi d'expériences (MLflow) n'est pas intégré.
- Le monitoring Prometheus et Grafana n'est pas encore dans le dépôt.
