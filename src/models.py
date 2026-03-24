import pandas as pd
import numpy as np
import joblib, os, warnings
warnings.filterwarnings("ignore")
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import shap

# ── Feature lists ─────────────────────────────────────────────────────────────
FEATURES = [
    "grid", "quali_position", "grid_norm", "front_row", "top5_grid",
    "rolling_pts", "rolling_pos", "rolling_dnf_rate",
    "elo", "drv_points", "drv_pos", "drv_wins",
    "con_points", "con_pos",
    "hist_circuit_pos", "grid_vs_champ", "quali_vs_teammate",
    "ct_mixed", "ct_power", "ct_street", "ct_tech",
    "is_wet_race", "air_temp", "track_temp", "wind_speed",
    "temp_delta", "high_wind", "wet_race_avg_pos",
]

SPRINT_FEATURES = [
    "grid", "quali_position", "grid_norm", "rolling_pts", "rolling_pos",
    "elo", "drv_points", "con_points", "ct_mixed", "ct_power",
    "ct_street", "ct_tech", "is_wet_race", "air_temp", "track_temp",
]

# ── 2026 Calendar — fully corrected as of March 2026 ─────────────────────────
# Bahrain GP and Saudi Arabian GP CANCELLED due to Middle East conflict
# Imola (Emilia Romagna GP) DROPPED from calendar
# Madrid NEW race added
# Sprint races: China, Miami, Canada, Great Britain, Netherlands, Singapore
# Season is now 22 rounds (down from original 24)
CALENDAR_2026 = [
    {"round":1,  "circuit":"albert_park",  "name":"Australian GP",           "date":"2026-03-08", "sprint":False, "est_rain":0.25, "est_temp":22, "est_track":30, "est_wind":12},
    {"round":2,  "circuit":"shanghai",     "name":"Chinese GP",              "date":"2026-03-15", "sprint":True,  "est_rain":0.15, "est_temp":18, "est_track":24, "est_wind":14},
    {"round":3,  "circuit":"suzuka",       "name":"Japanese GP",             "date":"2026-03-29", "sprint":False, "est_rain":0.20, "est_temp":16, "est_track":20, "est_wind":10},
    {"round":4,  "circuit":"miami",        "name":"Miami GP",                "date":"2026-05-03", "sprint":True,  "est_rain":0.30, "est_temp":27, "est_track":35, "est_wind":12},
    {"round":5,  "circuit":"villeneuve",   "name":"Canadian GP",             "date":"2026-05-24", "sprint":True,  "est_rain":0.25, "est_temp":22, "est_track":30, "est_wind":14},
    {"round":6,  "circuit":"monaco",       "name":"Monaco GP",               "date":"2026-06-07", "sprint":False, "est_rain":0.18, "est_temp":22, "est_track":28, "est_wind":8},
    {"round":7,  "circuit":"barcelona",    "name":"Barcelona-Catalunya GP",  "date":"2026-06-21", "sprint":False, "est_rain":0.08, "est_temp":26, "est_track":38, "est_wind":16},
    {"round":8,  "circuit":"red_bull_ring","name":"Austrian GP",             "date":"2026-07-05", "sprint":False, "est_rain":0.28, "est_temp":22, "est_track":32, "est_wind":10},
    {"round":9,  "circuit":"silverstone",  "name":"British GP",              "date":"2026-07-19", "sprint":True,  "est_rain":0.35, "est_temp":18, "est_track":28, "est_wind":20},
    {"round":10, "circuit":"hungaroring",  "name":"Hungarian GP",            "date":"2026-08-02", "sprint":False, "est_rain":0.15, "est_temp":30, "est_track":42, "est_wind":8},
    {"round":11, "circuit":"spa",          "name":"Belgian GP",              "date":"2026-08-16", "sprint":False, "est_rain":0.40, "est_temp":16, "est_track":22, "est_wind":18},
    {"round":12, "circuit":"zandvoort",    "name":"Dutch GP",                "date":"2026-08-30", "sprint":True,  "est_rain":0.30, "est_temp":18, "est_track":24, "est_wind":22},
    {"round":13, "circuit":"madrid",       "name":"Spanish GP (Madrid)",     "date":"2026-09-13", "sprint":False, "est_rain":0.08, "est_temp":28, "est_track":40, "est_wind":12},
    {"round":14, "circuit":"baku",         "name":"Azerbaijan GP",           "date":"2026-09-20", "sprint":False, "est_rain":0.05, "est_temp":24, "est_track":32, "est_wind":12},
    {"round":15, "circuit":"marina_bay",   "name":"Singapore GP",            "date":"2026-10-04", "sprint":True,  "est_rain":0.35, "est_temp":30, "est_track":38, "est_wind":6},
    {"round":16, "circuit":"americas",     "name":"US GP",                   "date":"2026-10-18", "sprint":False, "est_rain":0.20, "est_temp":24, "est_track":32, "est_wind":14},
    {"round":17, "circuit":"rodriguez",    "name":"Mexico City GP",          "date":"2026-10-25", "sprint":False, "est_rain":0.12, "est_temp":18, "est_track":26, "est_wind":10},
    {"round":18, "circuit":"interlagos",   "name":"São Paulo GP",            "date":"2026-11-08", "sprint":False, "est_rain":0.45, "est_temp":22, "est_track":30, "est_wind":14},
    {"round":19, "circuit":"las_vegas",    "name":"Las Vegas GP",            "date":"2026-11-21", "sprint":False, "est_rain":0.05, "est_temp":12, "est_track":16, "est_wind":10},
    {"round":20, "circuit":"losail",       "name":"Qatar GP",                "date":"2026-11-29", "sprint":False, "est_rain":0.02, "est_temp":26, "est_track":36, "est_wind":16},
    {"round":21, "circuit":"yas_marina",   "name":"Abu Dhabi GP",            "date":"2026-12-06", "sprint":False, "est_rain":0.02, "est_temp":28, "est_track":36, "est_wind":8},
]

# ── Complete 2026 F1 Grid — 11 teams, 22 drivers ──────────────────────────────
ACTIVE_DRIVERS = [
    "norris", "piastri",            # McLaren
    "leclerc", "hamilton",          # Ferrari
    "max_verstappen", "hadjar",     # Red Bull
    "russell", "antonelli",         # Mercedes
    "alonso", "stroll",             # Aston Martin
    "albon", "sainz",               # Williams
    "lawson", "lindblad",           # Racing Bulls
    "ocon", "bearman",              # Haas
    "gasly", "colapinto",           # Alpine
    "hulkenberg", "bortoleto",      # Audi (formerly Sauber)
    "perez", "bottas",              # Cadillac (NEW team)
]

# ── Driver → Constructor mapping 2026 ─────────────────────────────────────────
DRIVER_TEAM_2026 = {
    "norris":          "mclaren",
    "piastri":         "mclaren",
    "leclerc":         "ferrari",
    "hamilton":        "ferrari",
    "max_verstappen":  "red_bull",
    "hadjar":          "red_bull",
    "russell":         "mercedes",
    "antonelli":       "mercedes",
    "alonso":          "aston_martin",
    "stroll":          "aston_martin",
    "albon":           "williams",
    "sainz":           "williams",
    "lawson":          "racing_bulls",
    "lindblad":        "racing_bulls",
    "ocon":            "haas",
    "bearman":         "haas",
    "gasly":           "alpine",
    "colapinto":       "alpine",
    "hulkenberg":      "audi",
    "bortoleto":       "audi",
    "perez":           "cadillac",
    "bottas":          "cadillac",
}

# ELO OVERRIDES — applied to ALL drivers at prediction time.
# Purpose: correct for ELO drift from team switches, car changes, and 2026 regulation reset.
# Raw ELO from features reflects driver skill vs field they raced in 2018-2025.
# These overrides cap inflated values and lift suppressed ones.
#
# 2026 context: New technical regs — active aero, smaller cars — reshuffles the order.
# McLaren/Red Bull expected strong; Ferrari/Mercedes chasing; midfield compressed.
ELO_OVERRIDES_2026 = {
    # ── Top tier ──────────────────────────────────────────────────────────────
    "max_verstappen": 1950,   # Raw 2334 is unrealistic ceiling; cap to very strong
    "norris":         1820,   # Raw 1921 — McLaren #1, slight cap
    "leclerc":        1800,   # Raw 1841 — Ferrari, new regs suit him
    "piastri":        1780,   # Raw 1915 — McLaren #2, emerging
    "russell":        1760,   # Raw 2053 — OVERINFLATED; Mercedes mid-tier in 2026
    # ── Strong midfield ───────────────────────────────────────────────────────
    "hamilton":       1780,   # Raw 1652 — UNDERVALUED; Ferrari move, elite driver
    "alonso":         1700,   # Raw 1773 — experience advantage on street circuits
    "antonelli":      1640,   # Raw 2057 — OVERINFLATED rookie; cap to promising
    "sainz":          1660,   # Raw 1965 — Williams better than raw suggests
    "albon":          1580,   # Raw 1606 — Williams solid
    # ── Midfield ──────────────────────────────────────────────────────────────
    "lawson":         1560,   # Raw 1699 — slight cap, Racing Bulls midfield
    "hadjar":         1510,   # Raw 1505 — Red Bull junior, close to raw
    "ocon":           1520,   # Raw 1554 — Haas, reliable midfield
    "bearman":        1500,   # Raw 1468 — Haas, second season
    "hulkenberg":     1530,   # Raw 1414 — Audi, undervalued by raw ELO
    # ── Lower midfield ────────────────────────────────────────────────────────
    "gasly":          1490,   # Raw 1471 — Alpine, accurate
    "colapinto":      1470,   # Raw 1487 — Alpine, accurate
    "bortoleto":      1460,   # Raw 1470 — Audi rookie, accurate
    "bottas":         1480,   # Raw 1498 — Cadillac, slight bump for experience
    "perez":          1460,   # Raw 1441 — Cadillac new team
    "stroll":         1380,   # Raw 1353 — accurate, consistent backmarker
    "lindblad":       1390,   # Not in raw data — full rookie Racing Bulls
}

# ── Circuit type mapping ───────────────────────────────────────────────────────
CIRCUIT_TYPES = {
    "monaco":        "street",
    "baku":          "street",
    "marina_bay":    "street",
    "jeddah":        "street",
    "miami":         "street",
    "las_vegas":     "street",
    "albert_park":   "street",
    "monza":         "power",
    "spa":           "power",
    "silverstone":   "power",
    "red_bull_ring": "power",
    "interlagos":    "power",
    "bahrain":       "power",
    "hungaroring":   "tech",
    "barcelona":     "tech",
    "suzuka":        "tech",
    "yas_marina":    "tech",
    "zandvoort":     "tech",
    "catalunya":     "tech",
    "americas":      "mixed",
    "rodriguez":     "mixed",
    "losail":        "mixed",
    "villeneuve":    "mixed",
    "imola":         "mixed",
    "shanghai":      "mixed",
    "madrid":        "street",   # add this — Madrid is a street circuit
    
}


# Rebalanced for 2026 — accounts for new regulations reshuffling order
TEAM_BASELINE = {
    "red_bull":     {"rolling_pos": 2.5,  "con_points": 700, "con_pos": 1},
    "mclaren":      {"rolling_pos": 3.0,  "con_points": 666, "con_pos": 2},
    "ferrari":      {"rolling_pos": 3.5,  "con_points": 620, "con_pos": 3},
    "mercedes":     {"rolling_pos": 4.5,  "con_points": 550, "con_pos": 4},
    "aston_martin": {"rolling_pos": 7.0,  "con_points": 200, "con_pos": 5},
    "williams":     {"rolling_pos": 9.0,  "con_points": 140, "con_pos": 6},
    "alpine":       {"rolling_pos": 10.0, "con_points": 110, "con_pos": 7},
    "haas":         {"rolling_pos": 11.0, "con_points": 94,  "con_pos": 8},
    "racing_bulls": {"rolling_pos": 11.5, "con_points": 96,  "con_pos": 9},
    "audi":         {"rolling_pos": 13.0, "con_points": 24,  "con_pos": 10},
    "cadillac":     {"rolling_pos": 16.0, "con_points": 0,   "con_pos": 11},
}


# ═════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_data():
    df = pd.read_csv("data/processed/f1_features.csv")
    le_driver = LabelEncoder()
    le_team   = LabelEncoder()
    df["driver_enc"]      = le_driver.fit_transform(df["driver_id"])
    df["constructor_enc"] = le_team.fit_transform(df["constructor_id"])
    joblib.dump(le_driver, "models/le_driver.pkl")
    joblib.dump(le_team,   "models/le_team.pkl")
    for col in FEATURES:
        if col not in df.columns:
            df[col] = 0
    return df

def time_series_split(df, test_season=2025):
    train = df[df["season"] < test_season].copy()
    test  = df[df["season"] == test_season].copy()
    return train, test


# ═════════════════════════════════════════════════════════════════════════════
# MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def train_position_model(train, test):
    print("\n── Position predictor (XGBoost) ──")
    X_train = train[FEATURES].fillna(0)
    y_train = train["position"]
    X_test  = test[FEATURES].fillna(0)
    y_test  = test["position"]

    model = XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    print(f"  MAE on 2025 season: {mae:.2f} positions")

    print("  Computing SHAP values...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    pd.DataFrame(shap_values, columns=FEATURES).to_csv(
        "data/processed/shap_values.csv", index=False)
    pd.DataFrame({
        "feature":          FEATURES,
        "shap_importance":  np.abs(shap_values).mean(axis=0)
    }).sort_values("shap_importance", ascending=False).to_csv(
        "data/processed/shap_importance.csv", index=False)
    print("  SHAP saved → data/processed/shap_importance.csv")

    joblib.dump(model,     "models/xgb_position.pkl")
    joblib.dump(explainer, "models/shap_explainer.pkl")
    print("  Saved → models/xgb_position.pkl")
    return model, explainer, preds


def train_podium_model(train, test):
    print("\n── Podium classifier (Random Forest) ──")
    train = train.copy()
    test  = test.copy()
    train["podium"] = (train["position"] <= 3).astype(int)
    test["podium"]  = (test["position"] <= 3).astype(int)
    X_train = train[FEATURES].fillna(0)
    X_test  = test[FEATURES].fillna(0)
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, train["podium"])
    print(f"  Accuracy on 2025 season: {model.score(X_test, test['podium']):.1%}")
    joblib.dump(model, "models/rf_podium.pkl")
    print("  Saved → models/rf_podium.pkl")
    return model


def train_sprint_model(df):
    print("\n── Sprint predictor (XGBoost) ──")
    sprint_circuits = [
        "red_bull_ring", "interlagos", "baku",
        "americas", "miami", "losail", "shanghai"
    ]
    sprint_df = df[df["circuit_id"].isin(sprint_circuits)].copy()
    if len(sprint_df) < 50:
        print("  Not enough sprint data — using full dataset as proxy")
        sprint_df = df.copy()
    for col in SPRINT_FEATURES:
        if col not in sprint_df.columns:
            sprint_df[col] = 0
    train = sprint_df[sprint_df["season"] < 2025]
    model = XGBRegressor(
        n_estimators=200, learning_rate=0.08, max_depth=4,
        subsample=0.8, random_state=42, verbosity=0
    )
    model.fit(train[SPRINT_FEATURES].fillna(0), train["position"])
    joblib.dump(model, "models/xgb_sprint.pkl")
    print(f"  Trained on {len(train)} rows")
    print("  Saved → models/xgb_sprint.pkl")
    return model


# ═════════════════════════════════════════════════════════════════════════════
# BUILD DRIVER BASELINE — handles rookies + new teams
# ═════════════════════════════════════════════════════════════════════════════

def build_driver_baseline(df):
    """
    Returns one row per active 2026 driver.
    - Drivers with history → use their most recent race stats.
    - New drivers (rookies / Cadillac) → synthesise from team baseline + ELO.
    """
    known = (
        df[df["driver_id"].isin(ACTIVE_DRIVERS)]
        .sort_values(["season", "round"])
        .groupby("driver_id")
        .last()
        .reset_index()
    )

    missing_drivers = [d for d in ACTIVE_DRIVERS if d not in known["driver_id"].values]

    if missing_drivers:
        print(f"  Building synthetic baseline for: {missing_drivers}")
        median_features = known[FEATURES].median()
        new_rows = []

        for driver in missing_drivers:
            team    = DRIVER_TEAM_2026.get(driver, "cadillac")
            t_base  = TEAM_BASELINE.get(team, TEAM_BASELINE["cadillac"])
            row     = median_features.copy()

            # Apply driver-specific overrides
            row["elo"]              = ELO_OVERRIDES_2026.get(driver, 1430)
            row["rolling_pts"]      = max(0, 25 - t_base["rolling_pos"] * 1.2)
            row["rolling_pos"]      = t_base["rolling_pos"]
            row["rolling_dnf_rate"] = 0.10
            row["drv_points"]       = 0
            row["drv_pos"]          = t_base["con_pos"] * 2
            row["drv_wins"]         = 0
            row["con_points"]       = t_base["con_points"]
            row["con_pos"]          = t_base["con_pos"]
            row["grid_vs_champ"]    = 0
            row["quali_vs_teammate"]= 0
            row["front_row"]        = 0
            row["top5_grid"]        = 1 if t_base["rolling_pos"] < 6 else 0
            row["grid_norm"]        = 1 / t_base["rolling_pos"]
            row["grid"]             = t_base["rolling_pos"]
            row["quali_position"]   = t_base["rolling_pos"]
            row["hist_circuit_pos"] = t_base["rolling_pos"]
            row["wet_race_avg_pos"] = t_base["rolling_pos"] + 1
            row["is_wet_race"]      = 0
            row["air_temp"]         = 22
            row["track_temp"]       = 32
            row["wind_speed"]       = 12
            row["temp_delta"]       = 10
            row["high_wind"]        = 0

            new_row = pd.DataFrame([row])
            new_row["driver_id"]      = driver
            new_row["constructor_id"] = team
            new_rows.append(new_row)

        new_df = pd.concat(new_rows, ignore_index=True)
        latest = pd.concat([known, new_df], ignore_index=True)
    else:
        latest = known

    # Ensure constructor_id reflects 2026 team (some drivers switched teams)
    latest["constructor_id"] = latest["driver_id"].map(DRIVER_TEAM_2026).fillna(latest["constructor_id"])

    # FIX 6: Apply ELO overrides to ALL known drivers.
    # Corrects inflation (Russell 2053->1760) and suppression (Hamilton 1652->1780).
    for driver in latest["driver_id"].tolist():
        if driver in ELO_OVERRIDES_2026:
            latest.loc[latest["driver_id"] == driver, "elo"] = ELO_OVERRIDES_2026[driver]

    # FIX 6b: Update team context columns from 2026 team baseline for team switchers
    for driver in latest["driver_id"].tolist():
        team = DRIVER_TEAM_2026.get(driver)
        if team and team in TEAM_BASELINE:
            t_base = TEAM_BASELINE[team]
            latest.loc[latest["driver_id"] == driver, "con_points"] = t_base["con_points"]
            latest.loc[latest["driver_id"] == driver, "con_pos"]    = t_base["con_pos"]
            for col in ["team_rolling_pos", "team_rolling_pts"]:
                if col in latest.columns:
                    latest.loc[latest["driver_id"] == driver, col] = t_base["rolling_pos"]

    return latest


# ═════════════════════════════════════════════════════════════════════════════
# BUILD 2026 PREDICTIONS
# ═════════════════════════════════════════════════════════════════════════════

def build_2026_predictions(model_pos, model_pod, model_sprint, df):
    print("\n── Generating 2026 predictions for all 22 drivers ──")

    latest = build_driver_baseline(df)
    print(f"  Driver baseline built: {len(latest)} drivers")

    all_race_preds   = []
    all_sprint_preds = []

    for race_info in CALENDAR_2026:
        circuit = race_info["circuit"]
        ctype   = CIRCUIT_TYPES.get(circuit, "mixed")

        race_df = latest.copy()
        race_df["circuit_id"]         = circuit
        race_df["ct_street"]          = int(ctype == "street")
        race_df["ct_power"]           = int(ctype == "power")
        race_df["ct_tech"]            = int(ctype == "tech")
        race_df["ct_mixed"]           = int(ctype == "mixed")
        race_df["quali_vs_teammate"]  = 0
        race_df["is_wet_race"]        = int(race_info["est_rain"] > 0.25)
        race_df["air_temp"]           = race_info["est_temp"]
        race_df["track_temp"]         = race_info["est_track"]
        race_df["wind_speed"]         = race_info["est_wind"]
        race_df["temp_delta"]         = race_info["est_track"] - race_info["est_temp"]
        race_df["high_wind"]          = int(race_info["est_wind"] > 20)

        if "hist_circuit_pos" not in race_df.columns:
            race_df["hist_circuit_pos"] = race_df["rolling_pos"]
        race_df["hist_circuit_pos"]   = race_df["hist_circuit_pos"].fillna(race_df["rolling_pos"])

        if "wet_race_avg_pos" not in race_df.columns:
            race_df["wet_race_avg_pos"] = race_df["rolling_pos"]
        race_df["wet_race_avg_pos"]   = race_df["wet_race_avg_pos"].fillna(race_df["rolling_pos"])

        for col in FEATURES:
            if col not in race_df.columns:
                race_df[col] = 0

        X = race_df[FEATURES].fillna(0)
        race_df["pred_position"] = model_pos.predict(X)
        race_df["podium_prob"]   = model_pod.predict_proba(X)[:, 1]
        race_df["circuit"]       = circuit
        race_df["race_name"]     = race_info["name"]
        race_df["race_date"]     = race_info["date"]
        race_df["round"]         = race_info["round"]
        race_df["rain_prob"]     = race_info["est_rain"]
        race_df["sprint"]        = race_info["sprint"]
        race_df["est_temp"]      = race_info["est_temp"]
        race_df["est_wind"]      = race_info["est_wind"]

        keep = [
            "driver_id", "constructor_id", "circuit", "race_name", "race_date",
            "round", "pred_position", "podium_prob", "elo", "rolling_pts",
            "rain_prob", "sprint", "est_temp", "est_wind", "is_wet_race"
        ]
        all_race_preds.append(race_df[keep])

        if race_info["sprint"]:
            for col in SPRINT_FEATURES:
                if col not in race_df.columns:
                    race_df[col] = 0
            Xs = race_df[SPRINT_FEATURES].fillna(0)
            race_df["sprint_pred_pos"] = model_sprint.predict(Xs)
            sprint_keep = [
                "driver_id", "constructor_id", "circuit", "race_name",
                "race_date", "round", "sprint_pred_pos", "podium_prob", "elo"
            ]
            all_sprint_preds.append(race_df[sprint_keep])

    results = pd.concat(all_race_preds, ignore_index=True)
    results.to_csv("data/processed/predictions_2026.csv", index=False)
    print(f"  Race predictions saved → data/processed/predictions_2026.csv")

    if all_sprint_preds:
        sprint_results = pd.concat(all_sprint_preds, ignore_index=True)
        sprint_results.to_csv("data/processed/sprint_predictions_2026.csv", index=False)
        print(f"  Sprint predictions saved → data/processed/sprint_predictions_2026.csv")

    # ── Championship summary ──
    print("\n  ── Predicted 2026 Drivers Championship ──")
    champ = (
        results.groupby("driver_id")["pred_position"]
        .mean().sort_values().reset_index()
    )
    champ.columns = ["driver", "avg_predicted_position"]
    champ["team"] = champ["driver"].map(DRIVER_TEAM_2026)
    champ["avg_predicted_position"] = champ["avg_predicted_position"].round(2)
    print(champ.to_string(index=False))

    print("\n  ── Predicted 2026 Constructors Championship ──")
    con = (
        results.groupby("constructor_id")["pred_position"]
        .mean().sort_values().reset_index()
    )
    con.columns = ["constructor", "avg_predicted_position"]
    con["avg_predicted_position"] = con["avg_predicted_position"].round(2)
    print(con.to_string(index=False))

    return results


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    print("Loading data...")
    df = load_data()
    print(f"  {len(df)} rows loaded")

    train, test = time_series_split(df)
    print(f"  Train: {len(train)} rows | Test: {len(test)} rows")

    model_pos, explainer, pos_preds = train_position_model(train, test)
    model_pod                       = train_podium_model(train, test)
    model_sprint                    = train_sprint_model(df)

    build_2026_predictions(model_pos, model_pod, model_sprint, df)

    print("\nAll done! Run:  streamlit run app\\dashboard.py")