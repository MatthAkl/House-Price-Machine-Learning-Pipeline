# 🏠 House Price ML Pipeline — Snowflake

Pipeline complet de Data Engineering et Machine Learning développé entièrement dans Snowflake, sans export de données vers un environnement externe.

---

## 📋 Contexte

Ce projet a été réalisé dans le cadre de l'évaluation MLOps (MBA Big Data & IA — ESG). L'objectif est de construire un pipeline end-to-end permettant de prédire le prix de vente d'un bien immobilier à partir de ses caractéristiques, en exploitant les capacités natives de Snowflake (Snowpark, Model Registry, Streamlit).

---

## 📦 Dataset

- **Source** : `s3://logbrain-datalake/datasets/house_price/` (format JSON)
- **Volume** : 1 090 enregistrements, 13 colonnes
- **Variable cible** : `PRICE` (prix de vente en €)

### Variables explicatives

| Variable | Type | Description |
|----------|------|-------------|
| AREA | Numérique | Surface totale (m²) |
| BEDROOMS | Numérique | Nombre de chambres |
| BATHROOMS | Numérique | Nombre de salles de bain |
| STORIES | Numérique | Nombre d'étages |
| PARKING | Numérique | Places de stationnement |
| MAINROAD | Binaire | Accès route principale (yes/no) |
| GUESTROOM | Binaire | Chambre d'amis (yes/no) |
| BASEMENT | Binaire | Sous-sol (yes/no) |
| HOTWATERHEATING | Binaire | Chauffage eau chaude (yes/no) |
| AIRCONDITIONING | Binaire | Climatisation (yes/no) |
| PREFAREA | Binaire | Zone privilégiée (yes/no) |
| FURNISHINGSTATUS | Catégorielle | Ameublement (furnished / semi-furnished / unfurnished) |

---

## 🏗️ Architecture du pipeline

```
S3 (JSON)
   │
   ▼
Snowflake Stage
   │
   ▼
Table HOUSE_PRICE  ──► Exploration SQL
   │
   ▼
Snowpark (Python)
   │
   ├── Encodage des variables catégorielles
   ├── Normalisation (StandardScaler)
   └── Split Train/Test (80/20)
          │
          ▼
   Entraînement des modèles
   ├── Linear Regression
   ├── Random Forest
   └── XGBoost Regressor ◄── Meilleur modèle
          │
          ▼
   Optimisation (GridSearchCV)
          │
          ▼
   Snowflake Model Registry
          │
          ├── Inférence ──► Table HOUSE_PRICE_PREDICTIONS
          └── Streamlit App ──► Interface utilisateur
```

---

## 📊 Exploration des données

### Statistiques descriptives

| Métrique | PRICE | AREA |
|---------|-------|------|
| Min | 87 500 € | 33 m² |
| Max | 665 000 € | 324 m² |
| Moyenne | 237 663 € | 103 m² |
| Écart-type | 94 090 € | — |

### Distribution des variables catégorielles

| Variable | Valeur | Nb |
|----------|--------|-----|
| FURNISHINGSTATUS | furnished | 288 |
| FURNISHINGSTATUS | semi-furnished | 426 |
| FURNISHINGSTATUS | unfurnished | 376 |
| AIRCONDITIONING | yes | 356 |
| AIRCONDITIONING | no | 734 |
| GUESTROOM | yes | 187 |
| GUESTROOM | no | 903 |

### Corrélations avec le prix (top variables)

| Variable | Corrélation |
|----------|------------|
| AREA | **0.55** |
| BATHROOMS | **0.53** |
| STORIES | 0.44 |
| AIRCONDITIONING | 0.42 |
| PARKING | 0.38 |
| BEDROOMS | 0.35 |
| PREFAREA | 0.32 |
| MAINROAD | 0.31 |
| FURNISHINGSTATUS | 0.27 |
| HOTWATERHEATING | 0.10 |

> La surface et le nombre de salles de bain sont les facteurs les plus influents sur le prix.

---

## 🤖 Modèles entraînés

### Préparation des données
- Encodage binaire (yes → 1, no → 0) pour les variables booléennes
- Encodage ordinal pour `FURNISHINGSTATUS` (furnished=2, semi-furnished=1, unfurnished=0)
- Normalisation avec `StandardScaler`
- Split : 872 lignes train / 218 lignes test (80/20, random_state=42)

> **Note** : Le sujet mentionnait Logistic Regression, mais ce problème est une **régression** (prédiction d'un prix continu, pas une classification). Les métriques adaptées sont donc RMSE, MAE et R², et non Accuracy/Precision/Recall.

### Comparaison des modèles

| Modèle | RMSE | MAE | R² |
|--------|------|-----|----|
| Linear Regression | 53 985 € | 40 253 € | 0.6732 |
| Random Forest | 32 513 € | 19 587 € | 0.8815 |
| **XGBoost Regressor** | **27 517 €** | **12 757 €** | **0.9151** |

### Optimisation des hyperparamètres (GridSearchCV)

Paramètres testés sur XGBoost :

| Paramètre | Valeurs testées |
|-----------|----------------|
| n_estimators | 100, 200 |
| max_depth | 3, 5 |
| learning_rate | 0.05, 0.1 |
| subsample | 0.8, 1.0 |

- Cross-validation : 3 folds — 48 combinaisons testées
- **Meilleurs paramètres** : `learning_rate=0.1`, `max_depth=5`, `n_estimators=200`, `subsample=0.8`

| Modèle | RMSE | MAE | R² |
|--------|------|-----|----|
| XGBoost (défaut) | **27 517 €** | **12 757 €** | **0.9151** |
| XGBoost (GridSearch) | 29 531 € | 18 054 € | 0.9022 |

> Le modèle XGBoost avec ses paramètres par défaut s'est révélé légèrement plus performant que la version optimisée par GridSearch. Cela s'explique par la taille limitée de la grille de recherche (contrainte mémoire Snowflake) et par le fait que les hyperparamètres par défaut d'XGBoost sont déjà bien calibrés pour ce type de dataset.

### Modèle retenu

**XGBoost Regressor (paramètres par défaut)** avec un R² de **0.9151**, signifiant que le modèle explique **91.5% de la variance du prix**. L'erreur moyenne absolue de 12 757 € sur des prix allant jusqu'à 665 000 € représente une précision satisfaisante pour un modèle de première itération.

---

## 🗄️ Model Registry

Le modèle a été enregistré dans le **Snowflake Model Registry** :

```
Database  : HOUSE_PRICE_DB
Schema    : ML
Model     : HOUSE_PRICE_XGB
Version   : V1
Métriques : R²=0.9151 | RMSE=27 517 | MAE=12 757
```

---

## 🖥️ Application Streamlit

Une application Streamlit a été développée directement dans Snowflake (`HOUSE_PRICE_APP`), permettant aux utilisateurs métier de :

- Saisir les caractéristiques d'un bien via une interface interactive
- Obtenir une estimation de prix en temps réel
- Appeler le modèle enregistré dans le Model Registry via SQL natif

---

## 🛠️ Stack technique

| Composant | Outil |
|-----------|-------|
| Plateforme | Snowflake |
| Développement | Snowflake Notebooks |
| Manipulation données | Snowpark, Pandas |
| Machine Learning | scikit-learn, XGBoost |
| Model Registry | Snowflake ML Registry |
| Application | Streamlit in Snowflake |
| Source données | AWS S3 (JSON) |

---

## 📁 Structure du repo

```
├── HOUSE_PRICE_ML_PIPELINE.ipynb   # Notebook Snowflake exporté
├── HOUSE_PRICE_APP.py              # Code de l'application Streamlit
└── README.md                       # Ce fichier
```

---

## 👤 Auteur

**Matthieu Ayina** — MBA Big Data & IA, ESG Paris
