# Prédiction du prix immobilier : pipeline ML dans Snowflake

Pipeline complet, de l'ingestion des données à une application de prédiction, développé entièrement dans Snowflake, sans export des données vers un environnement externe.

Projet réalisé dans le cadre du module MLOps du MBA Big Data & IA (MBA ESG).

## Résultats clés

- Modèle retenu : XGBoost, avec un R² de 0,915 (91,5 % de la variance du prix expliquée)
- Erreur moyenne absolue de 12 757 € sur des prix allant de 87 500 € à 665 000 €
- Modèle versionné dans le Snowflake Model Registry et utilisable par une application Streamlit

## Données

- Source : fichiers JSON sur AWS S3, chargés via un stage Snowflake
- Volume : 1 090 biens, 13 colonnes
- Cible : PRICE (prix de vente en euros)
- Variables : surface, nombres de chambres, de salles de bain, d'étages et de places de parking, six caractéristiques oui/non (route principale, chambre d'amis, sous-sol, chauffage à eau chaude, climatisation, zone privilégiée) et l'ameublement

Les variables les plus liées au prix sont la surface (corrélation de 0,55) et le nombre de salles de bain (0,53).

## Pipeline

1. Ingestion : chargement des JSON depuis S3 dans la table HOUSE_PRICE, puis exploration en SQL
2. Préparation (Snowpark) : encodage des variables oui/non et de l'ameublement, normalisation, découpage 80/20 (872 biens d'entraînement, 218 de test)
3. Entraînement : régression linéaire, forêt aléatoire et XGBoost
4. Optimisation : recherche d'hyperparamètres sur XGBoost (GridSearchCV, 3 plis, 48 essais)
5. Déploiement : enregistrement du modèle dans le Model Registry, prédictions écrites dans la table HOUSE_PRICE_PREDICTIONS
6. Application : interface Streamlit in Snowflake où l'on saisit les caractéristiques d'un bien pour obtenir une estimation, via un appel SQL au modèle enregistré

Le prix étant une valeur continue, il s'agit d'un problème de régression : les modèles sont comparés avec le RMSE, le MAE et le R².

## Comparaison des modèles

| Modèle | RMSE | MAE | R² |
|---|---|---|---|
| Régression linéaire | 53 985 € | 40 253 € | 0,673 |
| Forêt aléatoire | 32 513 € | 19 587 € | 0,882 |
| XGBoost (paramètres par défaut) | 27 517 € | 12 757 € | 0,915 |
| XGBoost (après GridSearch) | 29 531 € | 18 054 € | 0,902 |

La version optimisée fait un peu moins bien que les paramètres par défaut, probablement à cause de la petite taille de la grille testée (limitée par la mémoire disponible dans Snowflake). Le modèle par défaut a donc été retenu.

## Stack

Snowflake (Notebooks, Snowpark, Model Registry, Streamlit in Snowflake), Python, pandas, scikit-learn, XGBoost, SQL, AWS S3

## Structure

```
HOUSE_PRICE_ML_PIPELINE.ipynb   notebook Snowflake exporté (ingestion, préparation, modèles, registre)
HOUSE_PRICE_APP.py              application Streamlit
```

## Limites

- Petit jeu de données (1 090 biens) : les performances devraient être confirmées sur un échantillon plus large
- Grille d'hyperparamètres réduite par les contraintes de mémoire
