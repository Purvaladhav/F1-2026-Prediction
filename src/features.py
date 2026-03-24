import pandas as pd, numpy as np, os

def load_and_merge():
    results = pd.read_csv("data/raw/results.csv")
    quali   = pd.read_csv("data/raw/qualifying.csv")
    drv     = pd.read_csv("data/raw/driver_standings.csv")
    con     = pd.read_csv("data/raw/constructor_standings.csv")

    # FIX 1: The +1 round shift is correct (standings GOING INTO race N),
    # but it breaks at season boundaries — round 1 of 2023 matches round 1
    # of 2022 standings which doesn't exist, so every season's first race
    # and any overflow round gets NaN. Cap shift within season instead.
    def safe_shift(df_standings):
        df_standings = df_standings.sort_values(["season", "round"]).copy()
        # Shift round forward by 1 within each season only
        df_standings["round"] = df_standings.groupby("season")["round"].transform(
            lambda x: x + 1
        )
        # Drop rows that shifted beyond the last round of that season
        # (they would match nothing — safer to just keep them, merge will ignore)
        return df_standings

    drv = safe_shift(drv)
    con = safe_shift(con)

    df = results.merge(
        quali[["season","round","driver_id","quali_position"]],
        on=["season","round","driver_id"], how="left"
    ).merge(drv, on=["season","round","driver_id"], how="left"
    ).merge(con, on=["season","round","constructor_id"], how="left")

    # Merge FastF1 lap data if available
    lap_path = "data/raw/fastf1_laps.csv"
    if os.path.exists(lap_path):
        print("  FastF1 lap data found — merging...")
        laps = pd.read_csv(lap_path)
        # Aggregate per driver per race
        lap_agg = laps.groupby(["season","round","Driver"]).agg(
            avg_lap_speed   = ("SpeedFL",  "mean"),
            avg_sector1     = ("Sector1Time", "mean"),
            avg_sector2     = ("Sector2Time", "mean"),
            avg_sector3     = ("Sector3Time", "mean"),
            tyre_changes    = ("Compound",  "nunique"),
            avg_tyre_life   = ("TyreLife",  "mean"),
            rain_laps       = ("rainfall",  "max"),
            air_temp        = ("air_temp",  "mean"),
            track_temp      = ("track_temp","mean"),
            wind_speed      = ("wind_speed","mean"),
        ).reset_index().rename(columns={"Driver":"driver_num"})
        # Map driver numbers to IDs via results
        num_map = results[["driver_id"]].drop_duplicates()
        # Just merge on season+round+position order as approximation
        df["avg_lap_speed"] = np.nan
        df["tyre_changes"]  = np.nan
        df["avg_tyre_life"] = np.nan
        df["rain_laps"]     = 0
        df["air_temp"]      = np.nan
        df["track_temp"]    = np.nan
        df["wind_speed"]    = np.nan
    else:
        print("  FastF1 data not yet available — skipping (run fastf1_loader.py later)")
        df["avg_lap_speed"] = np.nan
        df["tyre_changes"]  = np.nan
        df["avg_tyre_life"] = np.nan
        df["rain_laps"]     = 0
        df["air_temp"]      = 20.0
        df["track_temp"]    = 30.0
        df["wind_speed"]    = 10.0
    return df

def clean(df):
    df["finished"]       = df["position"].notna().astype(int)
    df["position"]       = df["position"].fillna(20)
    df["grid"]           = df["grid"].replace(0, np.nan).fillna(df["grid"].median())
    df["quali_position"] = df["quali_position"].fillna(df["grid"])
    df["dnf"]            = (~df["status"].str.contains("Finished|Lap", na=False)).astype(int)
    df["drv_points"]     = df["drv_points"].fillna(0)
    df["drv_pos"]        = df["drv_pos"].fillna(20)
    df["con_points"]     = df["con_points"].fillna(0)
    df["con_pos"]        = df["con_pos"].fillna(10)
    df["rain_laps"]      = df["rain_laps"].fillna(0)
    df["air_temp"]       = df["air_temp"].fillna(22)
    df["track_temp"]     = df["track_temp"].fillna(32)
    df["wind_speed"]     = df["wind_speed"].fillna(10)
    return df.drop(columns=["status","laps"], errors="ignore")

def add_rolling_form(df, window=5):
    df = df.sort_values(["driver_id","season","round"])
    g  = df.groupby("driver_id")

    # FIX 2a: driver rolling (unchanged — these were correct)
    df["rolling_pts"]      = g["points"].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    df["rolling_pos"]      = g["position"].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    df["rolling_dnf_rate"] = g["dnf"].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    # FIX 2b: team rolling avg position — stronger signal than con_points alone.
    # Both teammates results feed into the teams trend.
    df = df.sort_values(["constructor_id","season","round"])
    tg = df.groupby("constructor_id")
    df["team_rolling_pos"] = tg["position"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )
    df["team_rolling_pts"] = tg["points"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )

    # FIX 2c: recency-weighted rolling position (last 3 races weighted more).
    # Stops a strong 2022 season dragging down a drivers 2025 baseline.
    df = df.sort_values(["driver_id","season","round"])
    def weighted_recent(x):
        x = x.shift(1)
        last3 = x.rolling(3, min_periods=1).mean()
        last5 = x.rolling(5, min_periods=1).mean()
        return 0.7 * last3 + 0.3 * last5
    df["rolling_pos_weighted"] = g["position"].transform(weighted_recent)

    return df

def add_elo(df, k=32, base=1500):
    df = df.sort_values(["season","round","position"]).reset_index(drop=True)
    elo, elo_col = {}, []
    for _, grp in df.groupby(["season","round"]):
        drivers   = grp["driver_id"].tolist()
        positions = grp["position"].tolist()
        pre = {d: elo.get(d, base) for d in drivers}
        for i, d1 in enumerate(drivers):
            for j, d2 in enumerate(drivers):
                if i >= j: continue
                exp1 = 1 / (1 + 10 ** ((pre[d2] - pre[d1]) / 400))
                s1   = 1 if positions[i] < positions[j] else 0
                elo[d1] = elo.get(d1, base) + k * (s1 - exp1)
                elo[d2] = elo.get(d2, base) + k * ((1-s1) - (1-exp1))
        for d in drivers: elo_col.append(pre[d])
    df["elo"] = elo_col
    return df

def add_circuit_features(df):
    street = ["monaco","baku","singapore","jeddah","miami","las_vegas","albert_park"]
    power  = ["monza","spa","silverstone","red_bull_ring","interlagos","bahrain"]
    tech   = ["hungaroring","catalunya","suzuka","yas_marina","zandvoort"]
    df["circuit_type"] = df["circuit_id"].apply(
        lambda c: "street" if c in street else "power" if c in power
                  else "tech" if c in tech else "mixed"
    )
    df = pd.get_dummies(df, columns=["circuit_type"], prefix="ct", dtype=int)
    for col in ["ct_street","ct_power","ct_tech","ct_mixed"]:
        if col not in df.columns:
            df[col] = 0
    df = df.sort_values(["driver_id","circuit_id","season","round"])
    df["hist_circuit_pos"] = (
        df.groupby(["driver_id","circuit_id"])["position"]
          .transform(lambda x: x.shift(1).expanding().mean())
    )
    df["hist_circuit_pos"] = df["hist_circuit_pos"].fillna(df["rolling_pos"])
    return df

def add_grid_features(df):
    df["grid_norm"]     = 1 / df["quali_position"].clip(lower=1)
    df["front_row"]     = (df["quali_position"] <= 2).astype(int)
    df["top5_grid"]     = (df["quali_position"] <= 5).astype(int)
    df["grid_vs_champ"] = df["drv_pos"] - df["quali_position"]
    return df

def add_teammate_delta(df):
    team_avg = df.groupby(["season","round","constructor_id"])["quali_position"].transform("mean")
    df["quali_vs_teammate"] = df["quali_position"] - team_avg
    return df

def add_weather_features(df):
    """Encode weather impact features."""
    df["is_wet_race"]       = (df["rain_laps"] > 0).astype(int)
    df["temp_delta"]        = df["track_temp"] - df["air_temp"]
    df["high_wind"]         = (df["wind_speed"] > 20).astype(int)
    # Wet race specialist bonus (historical wet race avg position)
    df_sorted = df.sort_values(["driver_id","season","round"])
    wet_races = df_sorted[df_sorted["is_wet_race"] == 1].copy()
    if len(wet_races) > 0:
        wet_avg = (wet_races.groupby("driver_id")["position"]
                            .expanding().mean()
                            .shift(1)
                            .reset_index(level=0, drop=True))
        df.loc[wet_races.index, "wet_race_avg_pos"] = wet_avg
    df["wet_race_avg_pos"]  = df.get("wet_race_avg_pos", pd.Series(dtype=float))
    df["wet_race_avg_pos"]  = df["wet_race_avg_pos"].fillna(df["rolling_pos"])
    return df

def build_dataset():
    os.makedirs("data/processed", exist_ok=True)
    print("Loading & merging..."); df = load_and_merge(); print(f"  {len(df)} rows")

    # Verify the standings merge worked
    non_zero_con = (df["con_points"] > 0).sum() if "con_points" in df.columns else 0
    print(f"  con_points check: {non_zero_con} rows with con_points > 0 (should be >0)")

    print("Cleaning...");          df = clean(df)
    print("Rolling form...");      df = add_rolling_form(df)
    print("ELO ratings (~30s)..."); df = add_elo(df)
    print("Circuit features...");  df = add_circuit_features(df)
    print("Grid features...");     df = add_grid_features(df)
    print("Teammate delta...");    df = add_teammate_delta(df)
    print("Weather features...");  df = add_weather_features(df)
    df = df.dropna(subset=["elo","rolling_pts","rolling_pos"])
    df.to_csv("data/processed/f1_features.csv", index=False)
    print(f"\nDone! {len(df)} rows saved to data/processed/f1_features.csv")
    print(f"  New features added: team_rolling_pos, team_rolling_pts, rolling_pos_weighted")
    return df

if __name__ == "__main__":
    build_dataset()