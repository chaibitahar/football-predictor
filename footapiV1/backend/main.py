from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import numpy as np
import joblib
import json
import os
from scipy.stats import poisson

app = FastAPI(title="Football Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Configuration ligues ──────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

LEAGUES_CFG = {
    "PL": {
        "name": "Premier League", "flag": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
        "league_id": 39,
        "form":    "PL/team_latest_form_PL.csv",
        "home":    "PL/team_home_stats_PL.csv",
        "away":    "PL/team_away_stats_PL.csv",
        "h2h":     "PL/h2h_stats_PL.csv",
        "players": "PL/player_avg_ratings_PL.csv",
    },
    "LIGA": {
        "name": "La Liga", "flag": "🇪🇸",
        "league_id": 140,
        "form":    "LIGA/team_latest_form_LIGA.csv",
        "home":    "LIGA/team_home_stats_LIGA.csv",
        "away":    "LIGA/team_away_stats_LIGA.csv",
        "h2h":     "LIGA/h2h_stats_LIGA.csv",
        "players": "LIGA/player_avg_ratings_LIGA.csv",
    },
    "SERIEA": {
        "name": "Serie A", "flag": "🇮🇹",
        "league_id": 135,
        "form":    "SERIEA/team_latest_form_SERIEA.csv",
        "home":    "SERIEA/team_home_stats_SERIEA.csv",
        "away":    "SERIEA/team_away_stats_SERIEA.csv",
        "h2h":     "SERIEA/h2h_stats_SERIEA.csv",
        "players": "SERIEA/player_avg_ratings_SERIEA.csv",
    },
    "BUNDESLIGA": {
        "name": "Bundesliga", "flag": "🇩🇪",
        "league_id": 78,
        "form":    "BUNDESLIGA/team_latest_form_BUNDESLIGA.csv",
        "home":    "BUNDESLIGA/team_home_stats_BUNDESLIGA.csv",
        "away":    "BUNDESLIGA/team_away_stats_BUNDESLIGA.csv",
        "h2h":     "BUNDESLIGA/h2h_stats_BUNDESLIGA.csv",
        "players": "BUNDESLIGA/player_avg_ratings_BUNDESLIGA.csv",
    },
    "LIGUE 1": {
        "name": "LIGUE1", "flag": "🇫🇷",
        "league_id": 61,
        "form":    "LIGUE1/team_latest_form_LIGUE1.csv",
        "home":    "LIGUE1/team_home_stats_LIGUE1.csv",
        "away":    "LIGUE1/team_away_stats_LIGUE1.csv",
        "h2h":     "LIGUE1/h2h_stats_LIGUE1.csv",
        "players": "LIGUE1/player_avg_ratings_LIGUE1.csv",
    },
}

# ── Chargement logos ──────────────────────────────────────────
LOGOS_PATH = os.path.join(BASE, "..", "frontend", "logos.json")
try:
    with open(LOGOS_PATH, encoding="utf-8") as f:
        LOGOS = json.load(f)
except FileNotFoundError:
    LOGOS = {"league_info": {}, "team_logos": {}}

# ── Chargement modèles ────────────────────────────────────────
MODEL_DIR = os.path.join(BASE, "model")
poisson_home_model = joblib.load(os.path.join(MODEL_DIR, "poisson_home.pkl"))
poisson_away_model = joblib.load(os.path.join(MODEL_DIR, "poisson_away.pkl"))
FEATURES = joblib.load(os.path.join(MODEL_DIR, "features.pkl"))

# ── Cache données ─────────────────────────────────────────────
_cache = {}

def get_league_data(league_key: str):
    if league_key in _cache:
        return _cache[league_key]
    cfg = LEAGUES_CFG[league_key]
    data = {
        "form":    pd.read_csv(os.path.join(BASE, cfg["form"])),
        "home":    pd.read_csv(os.path.join(BASE, cfg["home"])),
        "away":    pd.read_csv(os.path.join(BASE, cfg["away"])),
        "h2h":     pd.read_csv(os.path.join(BASE, cfg["h2h"])),
        "players": pd.read_csv(os.path.join(BASE, cfg["players"])),
    }
    data["players"] = (data["players"]
        .sort_values("matches_played", ascending=False)
        .drop_duplicates(subset=["player_id"])
        .reset_index(drop=True))
    _cache[league_key] = data
    return data

# ── Helpers ───────────────────────────────────────────────────
def get_h2h(home, away, h2h_df):
    m1 = (h2h_df["team_a"]==home) & (h2h_df["team_b"]==away)
    m2 = (h2h_df["team_a"]==away) & (h2h_df["team_b"]==home)
    if m1.any():
        r = h2h_df[m1].iloc[0]
        return r["win_rate_a"], r["win_rate_b"], r["draw_rate"], r["goals_avg_a"], r["goals_avg_b"]
    elif m2.any():
        r = h2h_df[m2].iloc[0]
        return r["win_rate_b"], r["win_rate_a"], r["draw_rate"], r["goals_avg_b"], r["goals_avg_a"]
    return 0.33, 0.33, 0.33, 1.2, 1.2

def poisson_vnd(lh, la, max_goals=10):
    ph, pd_, pa = 0.0, 0.0, 0.0
    for h in range(max_goals):
        for a in range(max_goals):
            p = poisson.pmf(h, lh) * poisson.pmf(a, la)
            if h > a:    ph  += p
            elif h == a: pd_ += p
            else:        pa  += p
    return ph, pd_, pa

# ════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════

@app.get("/api/leagues")
def get_leagues():
    result = []
    for k, v in LEAGUES_CFG.items():
        league_logos = LOGOS.get("league_info", {}).get(k, {})
        result.append({
            "key":  k,
            "name": v["name"],
            "flag": v["flag"],
            "logo": league_logos.get("logo", ""),
        })
    return result

@app.get("/api/teams/{league_key}")
def get_teams(league_key: str):
    if league_key not in LEAGUES_CFG:
        raise HTTPException(404, "Ligue introuvable")
    data  = get_league_data(league_key)
    teams = sorted(data["form"]["team"].tolist())
    team_logos = LOGOS.get("team_logos", {}).get(league_key, {})
    return {
        "teams": [
            {"name": t, "logo": team_logos.get(t, "")}
            for t in teams
        ]
    }

@app.get("/api/players/{league_key}/{team}")
def get_players(league_key: str, team: str):
    if league_key not in LEAGUES_CFG:
        raise HTTPException(404, "Ligue introuvable")
    data    = get_league_data(league_key)
    pr      = data["players"]
    team_pr = pr[pr["team_name"] == team].copy()
    result  = {"G": [], "D": [], "M": [], "F": []}
    for pos in ["G", "D", "M", "F"]:
        pos_players = team_pr[team_pr["position"] == pos].sort_values("avg_rating", ascending=False)
        result[pos] = [
            {"id": int(r["player_id"]), "name": r["player_name"],
             "rating": round(float(r["avg_rating"]), 2), "matches": int(r["matches_played"])}
            for _, r in pos_players.iterrows()
        ]
    return result

class PredictRequest(BaseModel):
    league_key:   str
    home_team:    str
    away_team:    str
    home_players: Optional[list] = None
    away_players: Optional[list] = None

@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.league_key not in LEAGUES_CFG:
        raise HTTPException(404, "Ligue introuvable")

    cfg  = LEAGUES_CFG[req.league_key]
    data = get_league_data(req.league_key)

    hf  = data["form"][data["form"]["team"] == req.home_team].iloc[0]
    af  = data["form"][data["form"]["team"] == req.away_team].iloc[0]
    hs  = data["home"][data["home"]["team"] == req.home_team].iloc[0]
    as_ = data["away"][data["away"]["team"] == req.away_team].iloc[0]
    h2h_hw, h2h_aw, h2h_dr, h2h_hg, h2h_ag = get_h2h(req.home_team, req.away_team, data["h2h"])

    home_rating = round(float(np.mean(req.home_players)), 3) if req.home_players and len(req.home_players)==11 else float(hf["form_rating"])
    away_rating = round(float(np.mean(req.away_players)), 3) if req.away_players and len(req.away_players)==11 else float(af["form_rating"])

    row = {
        "home_form_goals_scored":   float(hf["form_goals_scored"]),
        "home_form_goals_conceded": float(hf["form_goals_conceded"]),
        "home_form_rating":         home_rating,
        "home_form_shots":          float(hf["form_shots"]),
        "home_form_possession":     float(hf["form_possession"]),
        "home_form_xg":             float(hf["form_xg"]),
        "home_form_points":         float(hf["form_points"]),
        "away_form_goals_scored":   float(af["form_goals_scored"]),
        "away_form_goals_conceded": float(af["form_goals_conceded"]),
        "away_form_rating":         away_rating,
        "away_form_shots":          float(af["form_shots"]),
        "away_form_possession":     float(af["form_possession"]),
        "away_form_xg":             float(af["form_xg"]),
        "away_form_points":         float(af["form_points"]),
        "home_win_rate":            float(hs["home_win_rate"]),
        "home_goals_avg":           float(hs["home_goals_avg"]),
        "away_win_rate":            float(as_["away_win_rate"]),
        "away_goals_avg":           float(as_["away_goals_avg"]),
        "xg_dispo":                 1,
        "league_id":                cfg["league_id"],
        "h2h_home_win_rate":        h2h_hw,
        "h2h_away_win_rate":        h2h_aw,
        "h2h_draw_rate":            h2h_dr,
        "h2h_home_goals":           h2h_hg,
        "h2h_away_goals":           h2h_ag,
    }

    X  = pd.DataFrame([row])[FEATURES]
    lh = float(poisson_home_model.predict(X)[0])
    la = float(poisson_away_model.predict(X)[0])

    p_home, p_draw, p_away = poisson_vnd(lh, la)

    scores = {}
    for h in range(8):
        for a in range(8):
            scores[f"{h}-{a}"] = round(float(poisson.pmf(h,lh) * poisson.pmf(a,la)) * 100, 2)
    top5 = sorted(scores.items(), key=lambda x: -x[1])[:5]

    team_logos = LOGOS.get("team_logos", {}).get(req.league_key, {})

    return {
        "home_win":        round(p_home * 100, 1),
        "draw":            round(p_draw * 100, 1),
        "away_win":        round(p_away * 100, 1),
        "lambda_home":     round(lh, 2),
        "lambda_away":     round(la, 2),
        "top5_scores":     [{"score": s, "prob": p} for s, p in top5],
        "home_rating_used": round(home_rating, 2),
        "away_rating_used": round(away_rating, 2),
        "composition_used": bool(req.home_players and len(req.home_players)==11),
        "home_logo":       team_logos.get(req.home_team, ""),
        "away_logo":       team_logos.get(req.away_team, ""),
    }
