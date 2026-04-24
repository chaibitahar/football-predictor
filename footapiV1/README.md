# ⚽ Football Predictor

> Prédiction de résultats de matchs de football professionnel européen par Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-Poisson-orange)](https://xgboost.readthedocs.io)

---

## 📌 Description

Football Predictor est un pipeline Machine Learning complet qui prédit les résultats (Victoire / Nul / Défaite) de matchs de football dans 5 ligues européennes majeures.

Le modèle utilise **XGBoost avec une distribution de Poisson** pour garantir que les probabilités V + N + D = 100% toujours, avec une cohérence mathématique entre les scores affichés et les probabilités.

**Performance :** 61.2% d'accuracy sur la Ligue 1 (au-dessus des bookmakers professionnels), 4 ligues sur 5 dans la fourchette 55-65%.

---

## 🏆 Ligues supportées

| Ligue | Pays | ID API |
|---|---|---|
| Premier League | 🏴 Angleterre | 39 |
| La Liga | 🇪🇸 Espagne | 140 |
| Serie A | 🇮🇹 Italie | 135 |
| Bundesliga | 🇩🇪 Allemagne | 78 |
| Ligue 1 | 🇫🇷 France | 61 |

---

## 📁 Structure du projet

```
footapiV1/
│
├── backend/
│   ├── main.py                        ← API FastAPI (4 endpoints)
│   ├── model/
│   │   ├── poisson_home.pkl           ← Modèle XGBoost buts domicile
│   │   ├── poisson_away.pkl           ← Modèle XGBoost buts extérieur
│   │   └── features.pkl               ← Liste des 25 features
│   ├── PL/                            ← Données Premier League
│   │   ├── df_PL_features.csv
│   │   ├── player_ratings_PL.csv
│   │   └── lookup_PL.csv
│   ├── LIGA/                          ← Données La Liga
│   ├── SERIEA/                        ← Données Serie A
│   ├── BUNDESLIGA/                    ← Données Bundesliga
│   └── LIGUE1/                        ← Données Ligue 1
│
├── frontend/
│   ├── index.html                     ← Interface web FIFA-style
│   └── logos.json                     ← Logos ligues + équipes
│
├── notebooks/
│   ├── 0a_collect_PL.ipynb            ← Collecte stats + ratings PL
│   ├── 0b_collect_PL_h2h.ipynb        ← Collecte H2H PL
│   ├── 0a_collect_LIGA.ipynb
│   ├── 0b_collect_LIGA_h2h.ipynb
│   ├── 0a_collect_SERIEA.ipynb
│   ├── 0b_collect_SERIEA_h2h.ipynb
│   ├── 0a_collect_BUNDESLIGA.ipynb
│   ├── 0b_collect_BUNDESLIGA_h2h.ipynb
│   ├── 0a_collect_LIGUE1.ipynb
│   ├── 0b_collect_LIGUE1_h2h.ipynb
│   ├── 1_preprocessing.ipynb          ← Nettoyage · 0 NaN · Variable cible
│   ├── 2_feature_engineering.ipynb    ← 25 features · shift(1) · rolling(5)
│   └── 3_training.ipynb               ← XGBoost Poisson · Optuna · Evaluation
│
├── requirements.txt                   ← Dépendances Python
└── README.md                          ← Ce fichier
```

---

## ⚙️ Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/VOTRE_USERNAME/football-predictor.git
cd football-predictor
```

### 2. Créer un environnement virtuel (recommandé)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 🚀 Lancement de l'application

L'application nécessite **deux terminaux** ouverts simultanément.

### Terminal 1 — Backend (API de prédiction)

```bash
cd backend
uvicorn main:app --reload
```

✅ Le serveur est prêt quand vous voyez :
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Terminal 2 — Frontend (Interface web)

```bash
cd frontend
python -m http.server 3000
```

### Ouvrir dans le navigateur

```
http://localhost:3000
```

> **Pourquoi deux terminaux ?** Le navigateur bloque les appels entre un fichier local et un serveur HTTP (erreur CORS). En lançant un serveur Python sur le port 3000, les deux serveurs communiquent correctement.

---

## 🎮 Utilisation

1. **Choisir la ligue** — cliquer sur une des 5 cartes de ligue
2. **Sélectionner les équipes** — domicile à gauche, extérieur à droite
3. **Composer les équipes** — terrain FIFA-style interactif, 11 joueurs par équipe, 5 formations disponibles
4. **Obtenir la prédiction** — probabilités V/N/D + Top 5 scores + lambda Poisson

---

## 🤖 Pipeline Machine Learning

```
Collecte API          →  8 995 matchs · 5 ligues · 5 saisons (2020-2024)
      ↓
Preprocessing         →  6 étapes · 0 NaN · Anti data leakage
      ↓
Feature Engineering   →  25 features · shift(1) + rolling(5)
      ↓
Modèle Poisson XGB    →  λ home + λ away → P(scores) → V/N/D
      ↓
Optimisation Optuna   →  50 trials · MAE 0.928 → 0.875 (-5.7%)
      ↓
Application Web       →  FastAPI + HTML/JS · Terrain SVG interactif
```

### Les 25 features

| Groupe | Nb | Description |
|---|---|---|
| Forme récente | 14 | Rolling 5 matchs avec shift(1) — goals, rating, shots, possession, xG, points × home + away |
| Avantage domicile | 4 | home/away win_rate et goals_avg sur 5 saisons |
| Head-to-Head | 5 | Historique des 10 dernières confrontations directes |
| Contextuelles | 2 | xg_dispo (fiabilité xG) · league_id (style de jeu) |

> **Note importante :** `comp_rating` a été exclu du modèle — data leakage confirmé (ratings Sofascore attribués après le match).

---

## 📊 Résultats

| Ligue | Accuracy | MAE buts |
|---|---|---|
| 🇫🇷 Ligue 1 | **61.2%** | 0.914 |
| 🇪🇸 La Liga | 55.9% | 0.822 |
| 🇮🇹 Serie A | 55.2% | 0.787 |
| 🏴 Premier League | 54.1% | 0.897 |
| 🇩🇪 Bundesliga | 53.9% | 0.909 |

> Les bookmakers professionnels atteignent 55-65% d'accuracy. Notre modèle est dans cette fourchette sur 4 ligues / 5.

---

## 🔌 API Endpoints

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/api/leagues` | Liste des 5 ligues avec logos |
| GET | `/api/teams/{league_key}` | Équipes d'une ligue avec logos |
| GET | `/api/players/{league_key}/{team}` | Joueurs par poste avec rating |
| POST | `/api/predict` | Prédiction V/N/D + Top 5 scores + lambda |

Documentation interactive : `http://localhost:8000/docs`

---

## 🔑 Données API Football

Les scripts de collecte nécessitent une clé API Football v3 (RapidAPI).  
Remplacez `VOTRE_CLE_API` dans les notebooks de collecte par votre clé.

```python
headers = {
    "X-RapidAPI-Key": "VOTRE_CLE_API",
    "X-RapidAPI-Host": "api-football-v1.p.rapidapi.com"
}
```

> Les données déjà collectées (CSV) sont incluses dans le dépôt — vous n'avez pas besoin de la clé API pour lancer l'application.

---

## ⚠️ Limites connues

- Données arrêtées à fin 2024 — les transferts et formes de 2025-2026 ne sont pas inclus
- Match nul difficile à prédire (1.1% de détection) — limite structurelle partagée par tous les modèles football
- Équipes nouvellement promues sans historique ne peuvent pas être prédites
- Champions League non supportée (modèle entraîné par ligue uniquement)

---

## 🗺️ Prochaines étapes

- [ ] Connexion API temps réel (données 2025-2026)
- [ ] ELO dynamique (remplacer home_win_rate statique)
- [ ] Module value betting (comparaison cotes bookmakers)
- [ ] Champions League (ELO cross-ligue)
- [ ] Déploiement en ligne (Railway / Render)

---

## 📄 Licence

Projet académique — Capstone IA · Avril 2026  
Usage non commercial uniquement.

> ⚠️ Football Predictor est un outil académique. Les prédictions ne constituent pas un conseil de pari. Jouez de façon responsable.
