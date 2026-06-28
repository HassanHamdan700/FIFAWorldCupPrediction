import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import math
import hashlib
import json
import warnings
import requests
warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

st.set_page_config(page_title="FIFA World Cup 2026 Prediction", layout="wide")
st.title("🏆 FIFA World Cup 2026 Prediction")
st.markdown("Enhanced model using all available datasets: historical matches (1930-2022), FIFA rankings, fixtures, and team data.")

RANDOM_STATE = 42
TARGETS = ["quarter_finalist", "semi_finalist", "finalist", "winner"]

BASE = os.path.join(os.path.dirname(__file__), "dataset")
D2 = os.path.join(BASE, "archive (2)")
D3 = os.path.join(BASE, "archive (3)")
D4 = os.path.join(BASE, "archive (4)")

train_path = os.path.join(D2, "train.csv")
test_path = os.path.join(D2, "test.csv")
matches_path = os.path.join(D4, "matches_1930_2022.csv")
ranking_path = os.path.join(D4, "fifa_ranking_2026-06-08.csv")
editions_path = os.path.join(D4, "world_cup.csv")
fixtures_path = os.path.join(D3, "wc_2026_fixtures.csv")
teams_path = os.path.join(D3, "wc_2026_teams.csv")

FOOTBALLDATA_API_KEY = "b541bf7e13f54f2888f0fbab1269f3c3"

FOOTBALLDATA_TO_ENGLISH = {
    "United States": "USA", "Turkey": "Türkiye",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Congo DR": "DR Congo", "Cape Verde Islands": "Cape Verde",
}

OPENFOOTBALL_PATH = os.path.join(os.path.dirname(__file__), "worldcup.json-master", "2026", "worldcup.json")

OPENFOOTBALL_TO_FIXTURES = {
    "Czech Republic": "Czechia",
    "Turkey": "Türkiye",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Cabo Verde": "Cape Verde",
}


@st.cache_data(ttl=3600)
def load_local_wc_data():
    try:
        if not os.path.exists(OPENFOOTBALL_PATH):
            return None
        with open(OPENFOOTBALL_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows = []
        for m in data.get("matches", []):
            t1 = OPENFOOTBALL_TO_FIXTURES.get(m["team1"], m["team1"])
            t2 = OPENFOOTBALL_TO_FIXTURES.get(m["team2"], m["team2"])
            score = m.get("score", {})
            ft = score.get("ft")
            has_ft = ft is not None and len(ft) == 2 and ft[0] is not None
            g1, g2 = ft if has_ft else (None, None)
            goals1 = m.get("goals1", []) or []
            goals2 = m.get("goals2", []) or []
            ht = score.get("ht")
            has_ht = ht is not None and len(ht) == 2 and ht[0] is not None
            rows.append({
                "team1": t1,
                "team2": t2,
                "score": f"{g1}-{g2}" if has_ft else "—",
                "finished": has_ft,
                "live": False,
                "date": m.get("date", "") + " " + m.get("time", ""),
                "round": m.get("round", ""),
                "ground": m.get("ground", ""),
                "group": m.get("group", ""),
                "goals1": goals1,
                "goals2": goals2,
                "ht_score": f"{ht[0]}-{ht[1]}" if has_ht else "",
                "num": m.get("num", 0),
            })
        return pd.DataFrame(rows)
    except Exception as e:
        return None

@st.cache_data(ttl=600)
def fetch_live_wc_data():
    try:
        headers = {"X-Auth-Token": FOOTBALLDATA_API_KEY}
        r = requests.get("https://api.football-data.org/v4/competitions/WC/matches", headers=headers, timeout=10)
        if r.status_code != 200:
            return None
        matches = r.json().get("matches", [])
        rows = []
        for m in matches:
            t1 = FOOTBALLDATA_TO_ENGLISH.get(m["homeTeam"]["name"], m["homeTeam"]["name"])
            t2 = FOOTBALLDATA_TO_ENGLISH.get(m["awayTeam"]["name"], m["awayTeam"]["name"])
            status = m["status"]
            score = m["score"]
            g1 = g2 = None
            live = status in ("LIVE", "PAUSED", "IN_PLAY")
            if status == "FINISHED":
                ft = score.get("fullTime", {})
                g1, g2 = ft.get("home"), ft.get("away")
            elif live:
                ht = score.get("halfTime", {})
                g1, g2 = ht.get("home"), ht.get("away")
            rows.append({
                "team1": t1, "team2": t2,
                "score": f"{g1}-{g2}" if g1 is not None else "—",
                "finished": status == "FINISHED",
                "live": live,
                "date": m.get("utcDate", ""),
            })
        return pd.DataFrame(rows)
    except Exception:
        return None

@st.cache_data
def load_and_clean():
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train["team"] = train["team"].replace({"Cura?o": "Curaçao", "Curacao": "Curaçao"})
    test["team"] = test["team"].replace({"Cura?o": "Curaçao", "Curacao": "Curaçao"})
    for target in TARGETS:
        train[target] = train[target].astype(int)

    ROUND16_TEAMS = {
        2002: ["Germany", "Paraguay", "Mexico", "United States", "Spain", "Ireland", "South Korea", "Italy",
               "Denmark", "England", "Brazil", "Belgium", "Sweden", "Senegal", "Japan", "Turkey"],
        2006: ["Germany", "Sweden", "Argentina", "Mexico", "England", "Ecuador", "Portugal", "Netherlands",
               "Italy", "Australia", "Switzerland", "Ukraine", "Brazil", "Ghana", "Spain", "France"],
        2010: ["Uruguay", "South Korea", "United States", "Ghana", "Netherlands", "Slovakia", "Brazil", "Chile",
               "Argentina", "Mexico", "Germany", "England", "Paraguay", "Japan", "Spain", "Portugal"],
        2014: ["Brazil", "Chile", "Colombia", "Uruguay", "France", "Nigeria", "Germany", "Algeria",
               "Netherlands", "Mexico", "Costa Rica", "Greece", "Argentina", "Switzerland", "Belgium", "United States"],
        2018: ["France", "Argentina", "Uruguay", "Portugal", "Spain", "Russia", "Croatia", "Denmark",
               "Brazil", "Mexico", "Belgium", "Japan", "Sweden", "Switzerland", "Colombia", "England"],
        2022: ["Netherlands", "United States", "Argentina", "Australia", "Japan", "Croatia", "Brazil", "South Korea",
               "England", "Senegal", "France", "Poland", "Morocco", "Spain", "Portugal", "Switzerland"],
    }
    HIST_COLS = ["world_cup_titles_before", "world_cup_participations_before", "groups_passed_before",
                 "round16_before", "quarterfinals_before", "semifinals_before", "finals_before"]

    def tournament_increment(row):
        year = int(row["version"])
        reached_r16 = int(row["team"] in ROUND16_TEAMS.get(year, []))
        return {"world_cup_titles_before": int(row["winner"]), "world_cup_participations_before": 1,
                "groups_passed_before": reached_r16, "round16_before": reached_r16,
                "quarterfinals_before": int(row["quarter_finalist"]),
                "semifinals_before": int(row["semi_finalist"]), "finals_before": int(row["finalist"])}

    def add_increment(values, inc, sign=1):
        values = values.copy()
        for col in HIST_COLS:
            values[col] = int(values[col]) + sign * int(inc[col])
            values[col] = max(values[col], 0)
        return values

    def reconstruct_history_for_team_before_year(full_df, team, year):
        team_rows = full_df[(full_df["team"] == team) & (full_df["version"] != year)].sort_values("version")
        if team_rows.empty:
            return None
        previous_rows = team_rows[team_rows["version"] < year]
        if len(previous_rows) > 0:
            base_row = previous_rows.iloc[-1]
            values = base_row[HIST_COLS].astype(int).to_dict()
            start_year = int(base_row["version"])
            rows_to_add = full_df[(full_df["team"] == team) & (full_df["version"] >= start_year) & (full_df["version"] < year)].sort_values("version")
            for _, row in rows_to_add.iterrows():
                values = add_increment(values, tournament_increment(row), sign=1)
            return values
        future_rows = team_rows[team_rows["version"] > year]
        if len(future_rows) > 0:
            base_row = future_rows.iloc[0]
            values = base_row[HIST_COLS].astype(int).to_dict()
            end_year = int(base_row["version"])
            rows_to_subtract = full_df[(full_df["team"] == team) & (full_df["version"] >= year) & (full_df["version"] < end_year)].sort_values("version")
            for _, row in rows_to_subtract.iterrows():
                values = add_increment(values, tournament_increment(row), sign=-1)
            return values
        return None

    full_df = pd.concat([train, test], ignore_index=True, sort=False)
    mask_2014 = train["version"] == 2014
    for idx, row in train.loc[mask_2014].iterrows():
        values = reconstruct_history_for_team_before_year(full_df, row["team"], 2014)
        if values is not None:
            for col in HIST_COLS:
                train.loc[idx, col] = values[col]

    col = "squad_total_market_value_eur"
    train[col] = train.groupby(["version", "continent"])[col].transform(lambda s: s.fillna(s.median()))
    train[col] = train.groupby("continent")[col].transform(lambda s: s.fillna(s.median()))
    train[col] = train[col].fillna(train[col].median())
    test[col] = test.groupby(["version", "continent"])[col].transform(lambda s: s.fillna(s.median()))
    test[col] = test.groupby("continent")[col].transform(lambda s: s.fillna(s.median()))
    test[col] = test[col].fillna(train[col].median())

    return train, test

@st.cache_data
def load_wc_match_stats():
    matches = pd.read_csv(matches_path)
    team_stats = {}

    for team_col, score_col, opp_score_col in [("home_team", "home_score", "away_score"), ("away_team", "away_score", "home_score")]:
        for _, row in matches.iterrows():
            team = row[team_col]
            if pd.isna(team):
                continue
            if team not in team_stats:
                team_stats[team] = {
                    "wc_matches": 0, "wc_wins": 0, "wc_draws": 0, "wc_losses": 0,
                    "wc_goals_scored": 0, "wc_goals_conceded": 0,
                    "wc_clean_sheets": 0, "wc_scored_2plus": 0,
                    "wc_group_matches": 0, "wc_group_wins": 0,
                    "wc_ko_matches": 0, "wc_ko_wins": 0,
                    "wc_penalty_shootouts": 0, "wc_penalty_wins": 0,
                    "wc_red_cards": 0,
                    "wc_recent_points": [], "wc_recent_gd": [],
                }
            s = team_stats[team]
            s["wc_matches"] += 1
            score = int(row[score_col]) if pd.notna(row[score_col]) else 0
            opp_score = int(row[opp_score_col]) if pd.notna(row[opp_score_col]) else 0
            s["wc_goals_scored"] += score
            s["wc_goals_conceded"] += opp_score
            if score > opp_score:
                s["wc_wins"] += 1
            elif score == opp_score:
                s["wc_draws"] += 1
            else:
                s["wc_losses"] += 1
            if opp_score == 0:
                s["wc_clean_sheets"] += 1
            if score >= 2:
                s["wc_scored_2plus"] += 1

            round_val = str(row.get("Round", ""))
            is_ko = any(kw in round_val for kw in ["Round of 16", "Quarter", "Semi", "Final", "3rd"])
            is_group = "Group" in round_val

            if is_ko:
                s["wc_ko_matches"] += 1
                if score > opp_score:
                    s["wc_ko_wins"] += 1
            if is_group:
                s["wc_group_matches"] += 1
                if score > opp_score:
                    s["wc_group_wins"] += 1

            # Penalty shootout detection
            if pd.notna(row.get("home_penalty_shootout_goal_long", np.nan)) or pd.notna(row.get("away_penalty_shootout_goal_long", np.nan)):
                s["wc_penalty_shootouts"] += 1
                # determine winner of shootout
                hp = str(row.get("home_penalty_shootout_goal_long", "0")).count(",") + 1 if pd.notna(row.get("home_penalty_shootout_goal_long")) else 0
                ap = str(row.get("away_penalty_shootout_goal_long", "0")).count(",") + 1 if pd.notna(row.get("away_penalty_shootout_goal_long")) else 0
                if team_col == "home_team" and hp > ap:
                    s["wc_penalty_wins"] += 1
                elif team_col == "away_team" and ap > hp:
                    s["wc_penalty_wins"] += 1

            rc_raw = row.get("home_red_card" if team_col == "home_team" else "away_red_card")
            rc_count = 0
            if pd.notna(rc_raw):
                rc_count = str(rc_raw).count("|") + 1
            s["wc_red_cards"] += rc_count

            year = row.get("Year", 0)
            if pd.notna(year) and int(year) >= 2010:
                pts = 3 if score > opp_score else 1 if score == opp_score else 0
                s["wc_recent_points"].append(pts)
                s["wc_recent_gd"].append(score - opp_score)

    df_stats = pd.DataFrame.from_dict(team_stats, orient="index")
    for c in ["wc_matches", "wc_wins", "wc_draws", "wc_losses", "wc_goals_scored",
              "wc_goals_conceded", "wc_clean_sheets", "wc_scored_2plus",
              "wc_group_matches", "wc_group_wins", "wc_ko_matches", "wc_ko_wins",
              "wc_penalty_shootouts", "wc_penalty_wins", "wc_red_cards"]:
        df_stats[c] = df_stats[c].astype(int)

    df_stats["wc_win_rate"] = np.where(df_stats["wc_matches"] > 0, df_stats["wc_wins"] / df_stats["wc_matches"], 0)
    df_stats["wc_avg_goals_scored"] = np.where(df_stats["wc_matches"] > 0, df_stats["wc_goals_scored"] / df_stats["wc_matches"], 0)
    df_stats["wc_avg_goals_conceded"] = np.where(df_stats["wc_matches"] > 0, df_stats["wc_goals_conceded"] / df_stats["wc_matches"], 0)
    df_stats["wc_avg_goal_diff"] = df_stats["wc_avg_goals_scored"] - df_stats["wc_avg_goals_conceded"]
    df_stats["wc_clean_sheet_rate"] = np.where(df_stats["wc_matches"] > 0, df_stats["wc_clean_sheets"] / df_stats["wc_matches"], 0)
    df_stats["wc_scored_2plus_rate"] = np.where(df_stats["wc_matches"] > 0, df_stats["wc_scored_2plus"] / df_stats["wc_matches"], 0)
    df_stats["wc_ko_rate"] = np.where(df_stats["wc_matches"] > 0, df_stats["wc_ko_matches"] / df_stats["wc_matches"], 0)
    df_stats["wc_ko_win_rate"] = np.where(df_stats["wc_ko_matches"] > 0, df_stats["wc_ko_wins"] / df_stats["wc_ko_matches"], 0)
    df_stats["wc_group_win_rate"] = np.where(df_stats["wc_group_matches"] > 0, df_stats["wc_group_wins"] / df_stats["wc_group_matches"], 0)
    df_stats["wc_penalty_experience"] = (df_stats["wc_penalty_shootouts"] > 0).astype(int)
    df_stats["wc_penalty_win_rate"] = np.where(df_stats["wc_penalty_shootouts"] > 0, df_stats["wc_penalty_wins"] / df_stats["wc_penalty_shootouts"], 0)
    df_stats["wc_red_cards_per_match"] = np.where(df_stats["wc_matches"] > 0, df_stats["wc_red_cards"] / df_stats["wc_matches"], 0)

    df_stats["wc_recent_avg_points"] = df_stats["wc_recent_points"].apply(lambda x: np.mean(x) if len(x) > 0 else 0)
    df_stats["wc_recent_avg_gd"] = df_stats["wc_recent_gd"].apply(lambda x: np.mean(x) if len(x) > 0 else 0)
    df_stats["wc_recent_form"] = df_stats["wc_recent_points"].apply(lambda x: np.sum(x[-5:]) if len(x) > 0 else 0)
    df_stats.drop(columns=["wc_recent_points", "wc_recent_gd"], inplace=True)

    df_stats.index.name = "team"
    return df_stats.reset_index()

@st.cache_data
def load_ranking_data():
    rank = pd.read_csv(ranking_path)
    rank["team"] = rank["team"].replace({"Curaçao": "Curaçao"})
    rank["rank_change"] = rank["previous_rank"] - rank["rank"]
    rank["points_change"] = rank["points"] - rank["previous_points"]
    rank["rank_momentum"] = np.where(rank["previous_rank"] > 0, (rank["previous_rank"] - rank["rank"]) / rank["previous_rank"], 0)
    return rank[["team", "rank", "points", "previous_rank", "previous_points",
                 "rank_change", "points_change", "rank_momentum", "rated_matches"]]

@st.cache_data
def load_fixtures():
    teams = pd.read_csv(teams_path)
    fixtures = pd.read_csv(fixtures_path)
    return teams, fixtures

def engineer_derived_features(df):
    df["goal_diff_last_4y"] = df["goals_scored_last_4y"] - df["goals_received_last_4y"]
    total_matches_4y = df["wins_last_4y"] + df["losses_last_4y"] + df["draws_last_4y"]
    df["win_ratio_last_4y"] = np.where(total_matches_4y > 0, df["wins_last_4y"] / total_matches_4y, 0)
    df["points_per_game_last_4y"] = np.where(total_matches_4y > 0, (3*df["wins_last_4y"] + df["draws_last_4y"]) / total_matches_4y, 0)
    df["loss_ratio_last_4y"] = np.where(total_matches_4y > 0, df["losses_last_4y"] / total_matches_4y, 0)

    df["market_value_per_rank"] = np.where(df["fifa_rank_pre_tournament"] > 0, df["squad_total_market_value_eur"] / df["fifa_rank_pre_tournament"], 0)
    df["market_value_per_point"] = np.where(df["fifa_points_pre_tournament"] > 0, df["squad_total_market_value_eur"] / df["fifa_points_pre_tournament"], 0)

    df["experience_index"] = df["world_cup_participations_before"] * df["squad_avg_age"] / 100
    df["titles_per_participation"] = np.where(df["world_cup_participations_before"] > 0, df["world_cup_titles_before"] / df["world_cup_participations_before"], 0)
    df["titles_weighted"] = df["world_cup_titles_before"] * 5  # scalar weighting

    df["stage_experience"] = (df["groups_passed_before"]*1 + df["round16_before"]*2 +
                              df["quarterfinals_before"]*3 + df["semifinals_before"]*4 +
                              df["finals_before"]*5)

    df["rank_x_participations"] = df["fifa_rank_pre_tournament"] * df["world_cup_participations_before"]
    df["rank_x_titles"] = df["fifa_rank_pre_tournament"] * df["world_cup_titles_before"]
    df["goals_per_game"] = np.where(total_matches_4y > 0, df["goals_scored_last_4y"] / total_matches_4y, 0)
    df["conceded_per_game"] = np.where(total_matches_4y > 0, df["goals_received_last_4y"] / total_matches_4y, 0)

    df["host_advance_bonus"] = df["is_host"] * 1.0

    return df

def merge_all_data(train, test):
    wc_stats = load_wc_match_stats()
    rankings = load_ranking_data()

    def normalize_team(name):
        return str(name).replace("Cura?o", "Curaçao").replace("Curacao", "Curaçao")\
                         .replace("Korea Republic", "South Korea").replace("IR Iran", "Iran")\
                         .replace("USA", "United States").replace("Côte d'Ivoire", "Ivory Coast")\
                         .replace("Bosnia-Herzegovina", "Bosnia and Herzegovina")

    wc_stats["team"] = wc_stats["team"].apply(normalize_team)
    rankings["team"] = rankings["team"].apply(normalize_team)

    def normalize_train_team(name):
        return str(name).replace("Cura?o", "Curaçao").replace("Curacao", "Curaçao")

    train["team"] = train["team"].apply(normalize_train_team)
    test["team"] = test["team"].apply(normalize_train_team)

    wc_stats = wc_stats.groupby("team").mean().reset_index()
    rankings = rankings.groupby("team").first().reset_index()

    train = train.merge(wc_stats, on="team", how="left")
    test = test.merge(wc_stats, on="team", how="left")
    train = train.merge(rankings, on="team", how="left", suffixes=("", "_rank"))
    test = test.merge(rankings, on="team", how="left", suffixes=("", "_rank"))

    train = engineer_derived_features(train)
    test = engineer_derived_features(test)

    for df in [train, test]:
        for c in df.columns:
            if df[c].dtype in ("float64", "float32"):
                med = df[c].median()
                if pd.notna(med):
                    df[c] = df[c].fillna(med)
        df.fillna(0, inplace=True)

    return train, test

@st.cache_resource
def train_models(train):
    CAT_FEATURES = ["team", "continent"]
    ID_COLS = ["version"]
    EXCLUDED_COLS = set(TARGETS + ID_COLS)
    FEATURES = [col for col in train.columns if col not in EXCLUDED_COLS]
    NUM_FEATURES = [col for col in FEATURES if col not in CAT_FEATURES]

    def make_ohe():
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", make_ohe())])
    preprocessor = ColumnTransformer(transformers=[("num", numeric_pipe, NUM_FEATURES), ("cat", categorical_pipe, CAT_FEATURES)])

    def make_pipeline(model):
        return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=2,
                                                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=2,
                                            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }
    best_model_names = {"quarter_finalist": "RandomForest", "semi_finalist": "ExtraTrees",
                        "finalist": "ExtraTrees", "winner": "RandomForest"}

    final_models = {}
    for target in TARGETS:
        model = models[best_model_names[target]]
        pipeline = make_pipeline(model)
        pipeline.fit(train[FEATURES], train[target])
        final_models[target] = pipeline
    return final_models, FEATURES

def poisson_pmf(k, lam):
    return (lam**k * np.exp(-lam)) / math.factorial(k)

def sim_match_score(s1, s2, seed_str, avg_goals=2.5, max_goals=7):
    """Deterministic weighted-random score from bivariate Poisson."""
    seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % (2**31)
    rng = np.random.RandomState(seed)
    lam1 = avg_goals * s1 / (s1 + s2) if s1 + s2 > 0 else avg_goals / 2
    lam2 = avg_goals * s2 / (s1 + s2) if s1 + s2 > 0 else avg_goals / 2
    probs, outcomes = [], []
    for a in range(max_goals):
        for b in range(max_goals):
            probs.append(poisson_pmf(a, lam1) * poisson_pmf(b, lam2))
            outcomes.append((a, b))
    probs = np.array(probs)
    probs /= probs.sum()
    idx = rng.choice(len(outcomes), p=probs)
    return outcomes[idx]

def predict_match_outcome(s1, s2, team1="", team2="", avg_goals=2.5):
    if s1 + s2 == 0:
        return "Draw", 0, 0
    g1, g2 = sim_match_score(s1, s2, f"{team1}|{team2}", avg_goals)
    if g1 > g2:
        return "Win", g1, g2
    elif g1 < g2:
        return "Loss", g1, g2
    return "Draw", g1, g2

def compute_group_standings(teams_df, fixtures_df, strength_map, group_letter, live_df=None):
    grp_teams = teams_df[teams_df["group"] == group_letter]["team"].tolist()
    grp_matches = fixtures_df[(fixtures_df["group"] == group_letter) & (fixtures_df["stage"] == "Group Stage")]
    standings = {t: {"Pts": 0, "W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0, "GD": 0} for t in grp_teams}
    match_preds = []
    for _, m in grp_matches.iterrows():
        t1, t2 = m["team1"], m["team2"]
        real = None
        t1_scorers, t2_scorers = [], []
        if live_df is not None:
            real_row = live_df[(live_df["team1"] == t1) & (live_df["team2"] == t2) & live_df["finished"]]
            swapped = False
            if len(real_row) == 0:
                real_row = live_df[(live_df["team1"] == t2) & (live_df["team2"] == t1) & live_df["finished"]]
                swapped = True
            if len(real_row) > 0:
                real = real_row.iloc[0]
                if "goals1" in live_df.columns:
                    if swapped:
                        t1_scorers = real.get("goals2", []) or []
                        t2_scorers = real.get("goals1", []) or []
                    else:
                        t1_scorers = real.get("goals1", []) or []
                        t2_scorers = real.get("goals2", []) or []
        if real is not None:
            score_parts = real["score"].split("-")
            raw_g1, raw_g2 = int(score_parts[0]), int(score_parts[1])
            if t1 == real["team1"]:
                g1, g2 = raw_g1, raw_g2
            else:
                g1, g2 = raw_g2, raw_g1
            outcome = "Draw" if g1 == g2 else "Win" if g1 > g2 else "Loss"
        else:
            outcome, g1, g2 = predict_match_outcome(strength_map.get(t1, 0), strength_map.get(t2, 0), t1, t2)
        for t, otc, gft, gat in [(t1, outcome, g1, g2), (t2, "Loss" if outcome == "Win" else "Win" if outcome == "Loss" else "Draw", g2, g1)]:
            st_row = standings[t]
            st_row["Pts"] += 3 if otc == "Win" else 1 if otc == "Draw" else 0
            st_row["W"] += 1 if otc == "Win" else 0
            st_row["D"] += 1 if otc == "Draw" else 0
            st_row["L"] += 1 if otc == "Loss" else 0
            st_row["GF"] += gft
            st_row["GA"] += gat
            st_row["GD"] += gft - gat
        label = f"{g1}-{g2}" + (" (LIVE)" if real is not None else "")
        scorers_str = ""
        if t1_scorers or t2_scorers:
            parts = []
            if t1_scorers:
                parts.append("🏠 " + "; ".join([f"{g.get('name','?')} {g.get('minute','')}'" for g in t1_scorers]))
            if t2_scorers:
                parts.append("✈️ " + "; ".join([f"{g.get('name','?')} {g.get('minute','')}'" for g in t2_scorers]))
            scorers_str = " | ".join(parts)
        match_preds.append({"Team 1": t1, "Team 2": t2, "Result": label, "Scorers": scorers_str, "Date": m["date"]})
    standings_df = pd.DataFrame(standings).T
    standings_df = standings_df.sort_values(["Pts", "GD", "GF"], ascending=False)
    standings_df.index.name = "Team"
    standings_df = standings_df.reset_index()
    standings_df.insert(0, "Pos", range(1, len(standings_df) + 1))
    return standings_df, pd.DataFrame(match_preds)

def compute_qualified_teams(teams_df, fixtures_df, strength_map, live_df=None):
    groups = sorted(teams_df["group"].unique())
    all_standings = {}
    all_third = []
    for g in groups:
        s_df, _ = compute_group_standings(teams_df, fixtures_df, strength_map, g, live_df)
        all_standings[g] = s_df
        if len(s_df) > 2:
            third = s_df.iloc[2]
            all_third.append((g, third["Team"], third["Pts"], third["GD"], third["GF"]))
    all_third.sort(key=lambda x: (x[2], x[3], x[4]), reverse=True)
    best_third_teams = {t[1] for t in all_third[:8]}
    return all_standings, best_third_teams


def main():
    with st.spinner("Loading and cleaning core data..."):
        train, test = load_and_clean()
    with st.spinner("Loading historical match data (1930-2022) and FIFA rankings..."):
        train, test = merge_all_data(train, test)
    with st.spinner("Training enhanced models..."):
        final_models, FEATURES = train_models(train)

    def predict_prob(pipeline, X):
        proba = pipeline.predict_proba(X)
        classes = list(pipeline.named_steps["model"].classes_)
        if 1 in classes:
            return proba[:, classes.index(1)]
        return np.zeros(len(X))

    predictions = test[["version", "team", "continent"]].copy()
    predictions["team"] = predictions["team"].replace({
        "Czech Republic": "Czechia", "Turkey": "Türkiye", "United States": "USA",
    })
    for target in TARGETS:
        predictions[f"p_{target}"] = predict_prob(final_models[target], test[FEATURES])
    predictions["score_quarter_finalist"] = predictions["p_quarter_finalist"]
    predictions["score_semi_finalist"] = predictions["p_quarter_finalist"] * predictions["p_semi_finalist"]
    predictions["score_finalist"] = predictions["score_semi_finalist"] * predictions["p_finalist"]
    predictions["score_winner"] = predictions["score_finalist"] * predictions["p_winner"]
    for target in TARGETS:
        predictions[f"pred_{target}"] = 0

    qf_idx = predictions.sort_values("score_quarter_finalist", ascending=False).head(8).index
    predictions.loc[qf_idx, "pred_quarter_finalist"] = 1
    semi_idx = predictions[predictions["pred_quarter_finalist"] == 1].sort_values("score_semi_finalist", ascending=False).head(4).index
    predictions.loc[semi_idx, "pred_semi_finalist"] = 1
    final_idx = predictions[predictions["pred_semi_finalist"] == 1].sort_values("score_finalist", ascending=False).head(2).index
    predictions.loc[final_idx, "pred_finalist"] = 1
    winner_idx = predictions[predictions["pred_finalist"] == 1].sort_values("score_winner", ascending=False).head(1).index
    predictions.loc[winner_idx, "pred_winner"] = 1

    st.header("2026 World Cup Prediction - Knockout Stage")
    col1, col2, col3, col4 = st.columns(4)
    qf_teams = predictions[predictions["pred_quarter_finalist"] == 1].sort_values("score_quarter_finalist", ascending=False)
    sf_teams = predictions[predictions["pred_semi_finalist"] == 1].sort_values("score_semi_finalist", ascending=False)
    f_teams = predictions[predictions["pred_finalist"] == 1].sort_values("score_finalist", ascending=False)
    w_teams = predictions[predictions["pred_winner"] == 1]
    with col1:
        st.subheader("Quarter-finalists (8)")
        for _, row in qf_teams.iterrows():
            st.write(f"**{row['team']}**")
    with col2:
        st.subheader("Semi-finalists (4)")
        for _, row in sf_teams.iterrows():
            st.write(f"**{row['team']}**")
    with col3:
        st.subheader("Finalists (2)")
        for _, row in f_teams.iterrows():
            st.write(f"**{row['team']}**")
    with col4:
        st.subheader("Champion 🏆")
        for _, row in w_teams.iterrows():
            st.markdown(f"<h2 style='color: gold;'>{row['team']}</h2>", unsafe_allow_html=True)

    strength_map = predictions.set_index("team")["score_quarter_finalist"].to_dict()
    teams_df, fixtures_df = load_fixtures()

    live_df = load_local_wc_data()
    source_label = "openfootball data"
    if live_df is None:
        live_df = fetch_live_wc_data()
        source_label = "football-data.org"
    if live_df is not None:
        played = live_df[live_df["finished"]]
        if len(played) > 0:
            st.divider()
            st.header(f"📊 Live Results ({source_label})")
            played_sorted = played.sort_values(["date", "num"]).reset_index(drop=True)

            def format_scorers(gl):
                if not gl or len(gl) == 0:
                    return ""
                parts = []
                for g in gl[:3]:
                    name = g.get("name", "?")
                    minute = str(g.get("minute", ""))
                    parts.append(f"{name} {minute}'")
                if len(gl) > 3:
                    parts.append(f"+{len(gl)-3}")
                return ", ".join(parts)

            rows = []
            correct = 0
            for _, m in played_sorted.iterrows():
                pred = strength_map.get(m["team1"], 0) - strength_map.get(m["team2"], 0)
                g1, g2 = int(m["score"].split("-")[0]), int(m["score"].split("-")[1])
                actual = g1 - g2
                outcome = "W" if actual > 0 else "D" if actual == 0 else "L"
                pred_outcome = "W" if pred > 0 else "D" if pred == 0 else "L"
                s1 = format_scorers(m.get("goals1"))
                s2 = format_scorers(m.get("goals2"))
                scorers = f"{s1}" + (f"  |  {s2}" if s2 else "")
                round_label = m.get("round", "").replace("Matchday ", "MD ")
                rows.append({
                    "Round": round_label,
                    "Team 1": m["team1"],
                    "Score": f"{g1}–{g2}",
                    "Team 2": m["team2"],
                    "HT": m.get("ht_score", ""),
                    "Scorers": scorers,
                    "Correct": "✓" if outcome == pred_outcome else "✗",
                })
                if outcome == pred_outcome:
                    correct += 1

            result_df = pd.DataFrame(rows)
            st.dataframe(
                result_df,
                column_config={
                    "Round": st.column_config.TextColumn("Round", width="small"),
                    "Score": st.column_config.TextColumn("Score", width="small",
                        help="Full-time score (en-dash)"),
                    "HT": st.column_config.TextColumn("HT", width="small",
                        help="Half-time score"),
                    "Scorers": st.column_config.TextColumn("Scorers", width="large"),
                    "Correct": st.column_config.TextColumn("✓", width="small",
                        help="Prediction correct?"),
                },
                use_container_width=True, hide_index=True,
            )

            acc = correct / len(played_sorted) * 100
            st.info(f"Prediction accuracy on finished matches: **{correct}/{len(played_sorted)}** ({acc:.0f}% — winner direction only)")

        st.divider()
        st.header("✅ Qualified Teams (Round of 32)")
        all_standings, best_third_teams = compute_qualified_teams(teams_df, fixtures_df, strength_map, live_df)
        cols = st.columns(4)
        for i, (g, s_df) in enumerate(sorted(all_standings.items())):
            with cols[i % 4]:
                st.markdown(f"**Group {g}**")
                for _, row in s_df.iterrows():
                    team = row["Team"]
                    pos = int(row["Pos"])
                    if pos <= 2:
                        ord = "st" if pos == 1 else "nd" if pos == 2 else "rd"
                        st.markdown(f"✅ **{team}** ({pos}{ord})")
                    elif team in best_third_teams:
                        st.markdown(f"⭐ {team} (3rd*)")
        st.caption(f"*Best 8 third-placed teams advance ({len(best_third_teams)} qualified from 12 groups)")

    st.divider()
    st.header("📅 2026 World Cup - Group Stage Predictions")

    groups = sorted(teams_df["group"].unique())
    group_tabs = st.tabs([f"Group {g}" for g in groups])
    for tab, g in zip(group_tabs, groups):
        with tab:
            grp_teams = teams_df[teams_df["group"] == g][["team", "fifa_rank", "confederation", "coach"]].reset_index(drop=True)
            grp_teams.columns = ["Team", "FIFA Rank", "Confederation", "Coach"]
            st.subheader(f"Group {g} Teams")
            st.dataframe(grp_teams, use_container_width=True, hide_index=True)

            standings_df, match_preds = compute_group_standings(teams_df, fixtures_df, strength_map, g, live_df)
            col_s, col_m = st.columns([1, 1.2])
            with col_s:
                st.subheader("Predicted Standings")
                def highlight_top2(row):
                    if row["Pos"] <= 2:
                        return ["background-color: #90ee90"] * len(row)
                    return [""] * len(row)
                st.dataframe(standings_df.style.apply(highlight_top2, axis=1), use_container_width=True, hide_index=True)
                st.caption("🟢 Top 2 advance to Round of 32")
            with col_m:
                st.subheader("Match Results")
                has_live = " (LIVE)" in match_preds.to_string()
                st.dataframe(match_preds, use_container_width=True, hide_index=True,
                             column_config={"Scorers": st.column_config.TextColumn("Scorers", width="medium")})
                if has_live:
                    st.caption("📡 Results marked (LIVE) are real match outcomes from openfootball data")

    st.divider()
    st.header("🔍 Team Selector")
    all_teams = sorted(predictions["team"].tolist())
    selected_team = st.selectbox("Choose a team:", all_teams)
    team_row = predictions[predictions["team"] == selected_team].iloc[0]

    stage_names = ["Quarter-finalist", "Semi-finalist", "Finalist", "Winner"]
    stage_keys = ["quarter_finalist", "semi_finalist", "finalist", "winner"]
    stage_preds = [team_row[f"pred_{k}"] for k in stage_keys]
    stage_probs = [team_row[f"p_{k}"] for k in stage_keys]
    stage_scores = [team_row[f"score_{k}"] for k in stage_keys]

    col_info, col_chart = st.columns([1, 1.5])
    with col_info:
        st.subheader(f"{selected_team}")
        st.write(f"**Continent:** {team_row['continent']}")
        st.markdown("**Stage Results:**")
        for i, sname in enumerate(stage_names):
            if stage_preds[i] == 1:
                st.markdown(f"✅ **{sname}** — Selected (Prob: {stage_probs[i]:.1%}, Score: {stage_scores[i]:.4f})")
            else:
                st.markdown(f"❌ {sname} — Not selected (Prob: {stage_probs[i]:.1%}, Score: {stage_scores[i]:.4f})")
        rank = predictions["score_winner"].rank(ascending=False).loc[team_row.name].astype(int)
        st.write(f"**Overall rank:** #{rank} / 48 teams")
    with col_chart:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]
        bars = ax.bar(stage_names, stage_probs, color=colors, alpha=0.8)
        for i, (bar, pred) in enumerate(zip(bars, stage_preds)):
            if pred == 1:
                bar.set_edgecolor("black")
                bar.set_linewidth(3)
        ax.set_ylabel("Probability")
        ax.set_title(f"{selected_team} — Stage Probabilities")
        ax.set_ylim(0, 1)
        for i, v in enumerate(stage_probs):
            ax.text(i, v + 0.02, f"{v:.1%}", ha="center", fontweight="bold")
        st.pyplot(fig)

    st.divider()
    st.header("⚔️ Head-to-Head Match Predictor")
    col_h1, col_h2, col_h3 = st.columns([1, 1, 2])
    with col_h1:
        team_a = st.selectbox("Team A", all_teams, key="h2h_a")
    with col_h2:
        team_b = st.selectbox("Team B", all_teams, key="h2h_b", index=min(1, len(all_teams) - 1))
    strength_a = strength_map.get(team_a, 0)
    strength_b = strength_map.get(team_b, 0)
    outcome, ga, gb = predict_match_outcome(strength_a, strength_b)
    team_a_prob = strength_a / (strength_a + strength_b) if (strength_a + strength_b) > 0 else 0.5
    team_b_prob = strength_b / (strength_a + strength_b) if (strength_a + strength_b) > 0 else 0.5
    with col_h3:
        st.markdown(
            f"<div style='text-align:center; padding:10px; border:2px solid #ddd; border-radius:10px;'>"
            f"<h2>{team_a} {ga} — {gb} {team_b}</h2>"
            f"<p style='font-size:1.1em; color:gray;'>({outcome})</p>"
            f"<p>Win probability: {team_a_prob:.1%} — {team_b_prob:.1%}</p>"
            f"<p style='font-size:0.9em; color:gray;'>Expected goals: {strength_a / (strength_a + strength_b) * 2.5:.2f} vs {strength_b / (strength_a + strength_b) * 2.5:.2f}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.header("📊 Full Predictions (All 48 Teams)")
    display_df = predictions.sort_values("score_quarter_finalist", ascending=False)[
        ["team", "continent", "p_quarter_finalist", "p_semi_finalist", "p_finalist", "p_winner",
         "score_quarter_finalist", "score_semi_finalist", "score_finalist", "score_winner",
         "pred_quarter_finalist", "pred_semi_finalist", "pred_finalist", "pred_winner"]
    ].reset_index(drop=True)
    display_df.columns = ["Team", "Continent", "P(Quarter)", "P(Semi)", "P(Final)", "P(Win)",
                          "Score QF", "Score SF", "Score F", "Score W",
                          "Pred QF", "Pred SF", "Pred F", "Pred W"]
    st.dataframe(display_df, use_container_width=True)

    st.divider()
    st.header("📈 Charts")
    tab1, tab2, tab3 = st.tabs(["Quarter-finalist Scores", "Winner Scores", "Stage Probabilities"])
    with tab1:
        fig, ax = plt.subplots(figsize=(10, 6))
        top15 = predictions.sort_values("score_quarter_finalist", ascending=True).tail(15)
        ax.barh(top15["team"], top15["score_quarter_finalist"], color="steelblue")
        ax.set_title("Top 15 teams by quarter-finalist score")
        ax.set_xlabel("Score")
        st.pyplot(fig)
    with tab2:
        fig, ax = plt.subplots(figsize=(10, 6))
        top15_w = predictions.sort_values("score_winner", ascending=True).tail(15)
        ax.barh(top15_w["team"], top15_w["score_winner"], color="gold")
        ax.set_title("Top 15 teams by cumulative winner score")
        ax.set_xlabel("Cumulative Score")
        st.pyplot(fig)
    with tab3:
        selected = predictions[predictions["pred_quarter_finalist"] == 1].sort_values("score_quarter_finalist", ascending=False)
        x = np.arange(len(selected))
        width = 0.2
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - 1.5*width, selected["p_quarter_finalist"], width, label="Quarter")
        ax.bar(x - 0.5*width, selected["p_semi_finalist"], width, label="Semi")
        ax.bar(x + 0.5*width, selected["p_finalist"], width, label="Final")
        ax.bar(x + 1.5*width, selected["p_winner"], width, label="Winner")
        ax.set_xticks(x)
        ax.set_xticklabels(selected["team"], rotation=45, ha="right")
        ax.set_title("Stage probabilities for predicted quarter-finalists")
        ax.set_ylabel("Probability")
        ax.legend()
        st.pyplot(fig)

    st.divider()
    st.header("📋 Raw Data")
    tab_a, tab_b = st.tabs(["Training Data", "2026 Teams"])
    with tab_a:
        st.dataframe(train, use_container_width=True)
    with tab_b:
        st.dataframe(test, use_container_width=True)

if __name__ == "__main__":
    main()
