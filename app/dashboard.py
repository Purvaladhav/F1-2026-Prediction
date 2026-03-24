import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib, os
from datetime import datetime

st.set_page_config(page_title="F1 2026 Predictor", page_icon="🏎️", layout="wide")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_predictions():
    return pd.read_csv("data/processed/predictions_2026.csv")

@st.cache_data
def load_features():
    return pd.read_csv("data/processed/f1_features.csv")

@st.cache_data
def load_shap():
    imp  = pd.read_csv("data/processed/shap_importance.csv")
    vals = pd.read_csv("data/processed/shap_values.csv")
    return imp, vals

@st.cache_data
def load_sprint():
    path = "data/processed/sprint_predictions_2026.csv"
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

# ── Display name mappings ─────────────────────────────────────────────────────
CONSTRUCTOR_DISPLAY = {
    "mclaren":      "McLaren",
    "ferrari":      "Ferrari",
    "red_bull":     "Red Bull",
    "mercedes":     "Mercedes",
    "aston_martin": "Aston Martin",
    "williams":     "Williams",
    "racing_bulls": "Racing Bulls",
    "haas":         "Haas",
    "alpine":       "Alpine",
    "audi":         "Audi",
    "cadillac":     "Cadillac 🆕",
}

DRIVER_DISPLAY = {
    "norris":         "Norris",
    "piastri":        "Piastri",
    "leclerc":        "Leclerc",
    "hamilton":       "Hamilton",
    "max_verstappen": "Verstappen",
    "hadjar":         "Hadjar",
    "russell":        "Russell",
    "antonelli":      "Antonelli",
    "alonso":         "Alonso",
    "stroll":         "Stroll",
    "albon":          "Albon",
    "sainz":          "Sainz",
    "lawson":         "Lawson",
    "lindblad":       "Lindblad ⭐",
    "ocon":           "Ocon",
    "bearman":        "Bearman",
    "gasly":          "Gasly",
    "colapinto":      "Colapinto",
    "hulkenberg":     "Hülkenberg",
    "bortoleto":      "Bortoleto",
    "perez":          "Pérez",
    "bottas":         "Bottas",
}

ACTIVE_DRIVERS = list(DRIVER_DISPLAY.keys())

CIRCUIT_TYPES = {
    "monaco":        "street",
    "baku":          "street",
    "marina_bay":    "street",
    "jeddah":        "street",
    "miami":         "street",
    "las_vegas":     "street",
    "albert_park":   "street",
    "madrid":        "street",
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
    "americas":      "mixed",
    "rodriguez":     "mixed",
    "losail":        "mixed",
    "villeneuve":    "mixed",
    "shanghai":      "mixed",
}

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

# ── Load everything ───────────────────────────────────────────────────────────
preds            = load_predictions()
preds            = preds[preds["driver_id"].isin(ACTIVE_DRIVERS)]
history          = load_features()
sprint           = load_sprint()
shap_imp, shap_vals = load_shap()
TODAY            = datetime.today()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🏎️ F1 2026 Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "🏆 Championship",
    "📅 2026 Calendar",
    "🏁 Race predictor",
    "⚡ Sprint predictor",
    "🌧️ Weather impact",
    "🔍 SHAP explainability",
    "📊 Driver comparison",
])
st.sidebar.markdown("---")
st.sidebar.caption("Model: XGBoost + Random Forest\nTrained on 2018–2025 data")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Championship
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏆 Championship":
    st.title("🏆 Predicted 2026 F1 Championship")

    # 2026 grid info expander
    with st.expander("📋 2026 grid — 11 teams, 22 drivers"):
        grid_data = pd.DataFrame({
            "Team":     ["McLaren","Ferrari","Red Bull","Mercedes","Aston Martin",
                         "Williams","Racing Bulls","Haas","Alpine","Audi","Cadillac 🆕"],
            "Driver 1": ["Norris","Leclerc","Verstappen","Russell","Alonso",
                         "Albon","Lawson","Ocon","Gasly","Hülkenberg","Pérez"],
            "Driver 2": ["Piastri","Hamilton","Hadjar","Antonelli","Stroll",
                         "Sainz","Lindblad ⭐","Bearman","Colapinto","Bortoleto","Bottas"],
            "Engine":   ["Mercedes","Ferrari","Honda","Mercedes","Honda",
                         "Mercedes","Honda","Ferrari","Mercedes","Audi","Ferrari"],
            "Note":     ["Reigning constructors","Hamilton move","Hadjar promoted","",
                         "Newey era","","Lindblad rookie","","","Formerly Sauber","NEW TEAM"],
        })
        st.dataframe(grid_data, hide_index=True, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Drivers championship")
        drv = (preds.groupby("driver_id")["pred_position"]
                    .mean().reset_index().sort_values("pred_position").head(22))
        drv.columns = ["driver_id", "Avg pos"]
        drv["Driver"] = drv["driver_id"].map(DRIVER_DISPLAY).fillna(drv["driver_id"])
        drv["Rank"]   = range(1, len(drv) + 1)
        drv["Avg pos"] = drv["Avg pos"].round(2)
        fig = px.bar(
            drv, x="Avg pos", y="Driver", orientation="h",
            color="Avg pos", color_continuous_scale="RdYlGn_r",
            hover_data={"Rank": True, "Avg pos": True},
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            showlegend=False, height=600,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Constructors championship")
        con = (preds.groupby("constructor_id")["pred_position"]
                    .mean().reset_index().sort_values("pred_position").head(11))
        con.columns = ["constructor_id", "Avg pos"]
        con["Constructor"] = con["constructor_id"].map(CONSTRUCTOR_DISPLAY).fillna(con["constructor_id"])
        con["Rank"]        = range(1, len(con) + 1)
        con["Avg pos"]     = con["Avg pos"].round(2)
        fig2 = px.bar(
            con, x="Avg pos", y="Constructor", orientation="h",
            color="Avg pos", color_continuous_scale="RdYlGn_r",
            hover_data={"Rank": True, "Avg pos": True},
        )
        fig2.update_layout(
            yaxis={"categoryorder": "total ascending"},
            showlegend=False, height=600,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Standings tables
    col3, col4 = st.columns(2)
    with col3:
        st.dataframe(
            drv[["Rank", "Driver", "Avg pos"]].reset_index(drop=True),
            hide_index=True, use_container_width=True,
        )
    with col4:
        st.dataframe(
            con[["Rank", "Constructor", "Avg pos"]].reset_index(drop=True),
            hide_index=True, use_container_width=True,
        )

    # Podium probability heatmap
    st.subheader("Podium probability heatmap — top 12 drivers")
    top_drivers = (preds.groupby("driver_id")["pred_position"]
                        .mean().sort_values().head(12).index.tolist())
    pivot = preds[preds["driver_id"].isin(top_drivers)].pivot_table(
        index="driver_id", columns="circuit", values="podium_prob", aggfunc="mean",
    )
    pivot.index = [DRIVER_DISPLAY.get(d, d) for d in pivot.index]
    fig3 = px.imshow(
        pivot, color_continuous_scale="RdYlGn",
        aspect="auto", zmin=0, zmax=1,
        labels={"color": "Podium prob"},
    )
    fig3.update_layout(height=450)
    st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — 2026 Calendar
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📅 2026 Calendar":
    st.title("📅 2026 F1 Calendar & Predictions")

    cal_df = (preds.drop_duplicates("round")
                   [["round","race_name","race_date","circuit",
                     "sprint","rain_prob","est_temp","est_wind"]]
                   .sort_values("round").copy())
    cal_df["race_date_dt"] = pd.to_datetime(cal_df["race_date"])

    upcoming = cal_df[cal_df["race_date_dt"] >= pd.Timestamp(TODAY)]
    next_date = upcoming["race_date_dt"].min() if len(upcoming) else None

    def race_status(d):
        if d < pd.Timestamp(TODAY):
            return "✅ Completed"
        elif next_date and d == next_date:
            return "🔜 Next race"
        return "🔮 Upcoming"

    cal_df["Status"]     = cal_df["race_date_dt"].apply(race_status)
    cal_df["Sprint"]     = cal_df["sprint"].apply(lambda x: "⚡ Yes" if x else "—")
    cal_df["Rain %"]     = (cal_df["rain_prob"] * 100).round(0).astype(int).astype(str) + "%"
    cal_df["Temp °C"]    = cal_df["est_temp"]
    cal_df["Wind km/h"]  = cal_df["est_wind"]

    if next_date:
        nr = cal_df[cal_df["race_date_dt"] == next_date].iloc[0]
        st.info(f"🔜 **Next race:** {nr['race_name']} — {nr['race_date']} "
                f"at {nr['circuit'].replace('_',' ').title()}")

    display = cal_df[["round","race_name","race_date","circuit",
                       "Status","Sprint","Rain %","Temp °C","Wind km/h"]].copy()
    display.columns = ["Rd","Race","Date","Circuit","Status","Sprint","Rain","Temp °C","Wind km/h"]
    st.dataframe(display, hide_index=True, use_container_width=True)

    # Predicted winner per round
    st.subheader("Predicted winner per round")
    winners = []
    for rnd in sorted(preds["round"].unique()):
        race = preds[preds["round"] == rnd].sort_values("pred_position")
        if len(race):
            row = race.iloc[0]
            winners.append({
                "Rd":    rnd,
                "Race":  row["race_name"],
                "Date":  row["race_date"],
                "Winner": DRIVER_DISPLAY.get(row["driver_id"], row["driver_id"]),
                "Team":   CONSTRUCTOR_DISPLAY.get(row["constructor_id"], row["constructor_id"]),
                "Podium %": f"{row['podium_prob']*100:.0f}%",
                "Rain %":   f"{row['rain_prob']*100:.0f}%",
            })
    win_df = pd.DataFrame(winners)
    st.dataframe(win_df, hide_index=True, use_container_width=True)

    win_counts = win_df["Winner"].value_counts().reset_index()
    win_counts.columns = ["Driver", "Predicted wins"]
    fig = px.bar(
        win_counts, x="Driver", y="Predicted wins",
        color="Predicted wins", color_continuous_scale="Reds",
        title="Predicted wins per driver — 2026 season",
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Race predictor
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏁 Race predictor":
    st.title("🏁 2026 Race Predictor")

    races        = preds.drop_duplicates("round")[["round","race_name"]].sort_values("round")
    race_options = {f"R{r['round']:02d} — {r['race_name']}": r["round"]
                    for _, r in races.iterrows()}
    selected_label = st.selectbox("Select race", list(race_options.keys()))
    selected_round = race_options[selected_label]

    race = (preds[preds["round"] == selected_round]
                 .sort_values("pred_position")
                 .reset_index(drop=True))
    race["Pos"] = range(1, len(race) + 1)

    info = race.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Circuit",          info["circuit"].replace("_", " ").title())
    c2.metric("Date",             info["race_date"])
    c3.metric("Rain probability", f"{info['rain_prob']*100:.0f}%")
    c4.metric("Est. temp",        f"{info['est_temp']}°C")

    st.markdown("---")

    if len(race) >= 3:
        p1, p2, p3 = st.columns(3)
        with p2:
            st.metric("🥇 Winner",
                      DRIVER_DISPLAY.get(race.iloc[0]["driver_id"], race.iloc[0]["driver_id"]),
                      f"{race.iloc[0]['podium_prob']*100:.0f}% podium prob")
        with p1:
            st.metric("🥈 2nd place",
                      DRIVER_DISPLAY.get(race.iloc[1]["driver_id"], race.iloc[1]["driver_id"]),
                      f"{race.iloc[1]['podium_prob']*100:.0f}% podium prob")
        with p3:
            st.metric("🥉 3rd place",
                      DRIVER_DISPLAY.get(race.iloc[2]["driver_id"], race.iloc[2]["driver_id"]),
                      f"{race.iloc[2]['podium_prob']*100:.0f}% podium prob")

    race["Driver"]      = race["driver_id"].map(DRIVER_DISPLAY).fillna(race["driver_id"])
    race["Constructor"] = race["constructor_id"].map(CONSTRUCTOR_DISPLAY).fillna(race["constructor_id"])

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            race.head(10), x="Driver", y="pred_position",
            color="pred_position", color_continuous_scale="RdYlGn_r",
            title="Predicted finishing position (lower = better)",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.bar(
            race.head(10), x="Driver", y="podium_prob",
            color="podium_prob", color_continuous_scale="RdYlGn",
            title="Podium probability",
        )
        fig2.update_yaxes(tickformat=".0%")
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Full predicted grid")
    grid_display = race[["Pos","Driver","Constructor","podium_prob","elo","rolling_pts"]].copy()
    grid_display.columns = ["Pos","Driver","Team","Podium %","ELO","Recent pts avg"]
    grid_display["Podium %"]       = (grid_display["Podium %"] * 100).round(1).astype(str) + "%"
    grid_display["ELO"]            = grid_display["ELO"].round(0).astype(int)
    grid_display["Recent pts avg"] = grid_display["Recent pts avg"].round(2)
    st.dataframe(grid_display, hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Sprint predictor
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚡ Sprint predictor":
    st.title("⚡ 2026 Sprint Race Predictor")
    st.caption("Sprint races: China, Miami, Canada, Great Britain, Netherlands, Singapore")

    if sprint.empty:
        st.warning("Sprint predictions not found. Run `python src/models.py` first.")
    else:
        sprint_f = sprint[sprint["driver_id"].isin(ACTIVE_DRIVERS)].copy()
        sprint_f["Driver"]      = sprint_f["driver_id"].map(DRIVER_DISPLAY).fillna(sprint_f["driver_id"])
        sprint_f["Constructor"] = sprint_f["constructor_id"].map(CONSTRUCTOR_DISPLAY).fillna(sprint_f["constructor_id"])

        sprint_races = sprint_f.drop_duplicates("round")[["round","race_name"]].sort_values("round")
        options = {f"R{r['round']:02d} — {r['race_name']} Sprint": r["round"]
                   for _, r in sprint_races.iterrows()}
        selected = st.selectbox("Select sprint race", list(options.keys()))
        rnd      = options[selected]

        race = sprint_f[sprint_f["round"] == rnd].sort_values("sprint_pred_pos").reset_index(drop=True)
        race["Pos"] = range(1, len(race) + 1)

        st.info(f"Sprint races award points for top 8 finishers. "
                f"Predicted sprint winner: **{race.iloc[0]['Driver']}**")

        if len(race) >= 3:
            p1, p2, p3 = st.columns(3)
            with p2: st.metric("🥇 Sprint winner", race.iloc[0]["Driver"])
            with p1: st.metric("🥈 2nd place",     race.iloc[1]["Driver"])
            with p3: st.metric("🥉 3rd place",      race.iloc[2]["Driver"])

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                race.head(8), x="Driver", y="sprint_pred_pos",
                color="sprint_pred_pos", color_continuous_scale="RdYlGn_r",
                title="Predicted sprint position (top 8 score points)",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            points_map = {1:8, 2:7, 3:6, 4:5, 5:4, 6:3, 7:2, 8:1}
            race["Sprint pts"] = [points_map.get(i + 1, 0) for i in range(len(race))]
            fig2 = px.bar(
                race.head(8), x="Driver", y="Sprint pts",
                color="Sprint pts", color_continuous_scale="Oranges",
                title="Predicted sprint points awarded",
            )
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Full sprint grid")
        display = race[["Pos","Driver","Constructor","Sprint pts","elo"]].copy()
        display.columns = ["Pos","Driver","Team","Sprint pts","ELO"]
        display["ELO"] = display["ELO"].round(0).astype(int)
        st.dataframe(display, hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Weather impact
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🌧️ Weather impact":
    st.title("🌧️ Weather impact on predictions")
    st.caption("Adjust weather sliders to see how conditions shift race predictions in real time")

    races   = preds.drop_duplicates("round")[["round","race_name"]].sort_values("round")
    options = {f"R{r['round']:02d} — {r['race_name']}": r["round"] for _, r in races.iterrows()}
    selected = st.selectbox("Select race", list(options.keys()))
    rnd      = options[selected]

    col1, col2, col3 = st.columns(3)
    rain_prob   = col1.slider("Rain probability",     0.0, 1.0, 0.1, 0.05, format="%.0f%%")
    temperature = col2.slider("Air temperature (°C)", 5, 40, 22)
    wind        = col3.slider("Wind speed (km/h)",    0, 50, 12)

    try:
        model_pos = joblib.load("models/xgb_position.pkl")
        model_pod = joblib.load("models/rf_podium.pkl")

        base_race = preds[preds["round"] == rnd].copy()
        circuit   = base_race.iloc[0]["circuit"]
        ctype     = CIRCUIT_TYPES.get(circuit, "mixed")

        # Build feature rows from historical data + new weather
        df_feat = (history[history["driver_id"].isin(ACTIVE_DRIVERS)]
                          .sort_values(["season","round"])
                          .groupby("driver_id").last().reset_index())

        race_df = df_feat.copy()
        race_df["constructor_id"]    = race_df["driver_id"].map(
            {d: preds[preds["driver_id"]==d]["constructor_id"].iloc[0]
             for d in race_df["driver_id"] if len(preds[preds["driver_id"]==d]) > 0}
        ).fillna(race_df["constructor_id"])
        race_df["ct_street"]         = int(ctype == "street")
        race_df["ct_power"]          = int(ctype == "power")
        race_df["ct_tech"]           = int(ctype == "tech")
        race_df["ct_mixed"]          = int(ctype == "mixed")
        race_df["quali_vs_teammate"] = 0
        race_df["is_wet_race"]       = int(rain_prob > 0.25)
        race_df["air_temp"]          = temperature
        race_df["track_temp"]        = temperature + 10
        race_df["wind_speed"]        = wind
        race_df["temp_delta"]        = 10
        race_df["high_wind"]         = int(wind > 20)
        for col in ["hist_circuit_pos", "wet_race_avg_pos"]:
            if col not in race_df.columns:
                race_df[col] = race_df["rolling_pos"]
            race_df[col] = race_df[col].fillna(race_df["rolling_pos"])
        for col in FEATURES:
            if col not in race_df.columns:
                race_df[col] = 0

        X = race_df[FEATURES].fillna(0)
        race_df["pred_position"] = model_pos.predict(X)
        race_df["podium_prob"]   = model_pod.predict_proba(X)[:, 1]
        race_df = race_df.sort_values("pred_position").reset_index(drop=True)
        race_df["Driver"]      = race_df["driver_id"].map(DRIVER_DISPLAY).fillna(race_df["driver_id"])
        race_df["Constructor"] = race_df["constructor_id"].map(CONSTRUCTOR_DISPLAY).fillna(race_df["constructor_id"])

        # Condition banners
        if rain_prob > 0.5:
            st.error("🌧️ Wet race — significant strategy shake-up expected")
        elif rain_prob > 0.25:
            st.warning("🌦️ Mixed conditions — rain likely mid-race")
        else:
            st.success("☀️ Dry race predicted")
        if wind > 30:
            st.warning(f"💨 High wind ({wind} km/h) — aero-sensitive cars most affected")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                race_df.head(10), x="Driver", y="pred_position",
                color="pred_position", color_continuous_scale="RdYlGn_r",
                title=f"Predicted positions — rain {rain_prob*100:.0f}%  "
                      f"temp {temperature}°C  wind {wind}km/h",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.bar(
                race_df.head(10), x="Driver", y="podium_prob",
                color="podium_prob", color_continuous_scale="Blues",
                title="Podium probability under these conditions",
            )
            fig2.update_yaxes(tickformat=".0%")
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        # Dry vs wet comparison
        st.subheader("Dry vs wet comparison")
        dry_df = df_feat.copy()
        dry_df["ct_street"]          = int(ctype == "street")
        dry_df["ct_power"]           = int(ctype == "power")
        dry_df["ct_tech"]            = int(ctype == "tech")
        dry_df["ct_mixed"]           = int(ctype == "mixed")
        dry_df["quali_vs_teammate"]  = 0
        dry_df["is_wet_race"]        = 0
        dry_df["air_temp"]           = 22
        dry_df["track_temp"]         = 32
        dry_df["wind_speed"]         = 10
        dry_df["temp_delta"]         = 10
        dry_df["high_wind"]          = 0
        for col in ["hist_circuit_pos", "wet_race_avg_pos"]:
            if col not in dry_df.columns:
                dry_df[col] = dry_df["rolling_pos"]
            dry_df[col] = dry_df[col].fillna(dry_df["rolling_pos"])
        for col in FEATURES:
            if col not in dry_df.columns:
                dry_df[col] = 0
        dry_df["pred_dry"] = model_pos.predict(dry_df[FEATURES].fillna(0))

        compare = race_df[["driver_id","Driver","pred_position"]].merge(
            dry_df[["driver_id","pred_dry"]], on="driver_id", how="left")
        compare["Wet advantage"] = (compare["pred_dry"] - compare["pred_position"]).round(2)
        compare = compare.sort_values("pred_position")
        compare.columns = ["driver_id","Driver","Wet pos","Dry pos","Wet advantage"]
        st.dataframe(
            compare[["Driver","Wet pos","Dry pos","Wet advantage"]].head(12),
            hide_index=True, use_container_width=True,
        )
        st.caption("Positive wet advantage = driver performs BETTER in wet than dry")

    except Exception as e:
        st.error(f"Model load error: {e} — run `python src/models.py` first.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — SHAP explainability
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 SHAP explainability":
    st.title("🔍 SHAP — Why did the model predict this?")
    st.caption("SHAP (SHapley Additive exPlanations) shows which features pushed each prediction up or down")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Global feature importance")
        fig = px.bar(
            shap_imp.head(15), x="shap_importance", y="feature",
            orientation="h", color="shap_importance",
            color_continuous_scale="Reds",
            title="Mean |SHAP value| — higher = more impact",
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            showlegend=False, height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Feature explanations")
        explanations = {
            "grid_vs_champ":      "Championship pos minus grid — captures overperformance vs car",
            "quali_position":     "Starting grid — single strongest predictor",
            "grid_norm":          "1/grid — non-linear pole advantage",
            "elo":                "Driver skill rating updated after every race",
            "rolling_pts":        "Avg points scored in last 5 races",
            "rolling_pos":        "Avg finishing position in last 5 races",
            "hist_circuit_pos":   "Driver historical avg at this specific circuit",
            "drv_points":         "Championship points before this race",
            "con_points":         "Constructor points — proxy for car speed",
            "is_wet_race":        "1 if rain expected — reshuffles the order",
            "air_temp":           "Ambient temp — affects tyre degradation rates",
            "track_temp":         "Surface temp — affects grip and tyre choice",
            "wind_speed":         "Wind — affects high-downforce cars more",
            "wet_race_avg_pos":   "Driver historical avg position in wet races",
            "temp_delta":         "Track minus air temp — affects tyre warm-up",
        }
        for feat, desc in explanations.items():
            val = shap_imp[shap_imp["feature"] == feat]["shap_importance"].values
            imp_str = f"`{val[0]:.4f}`" if len(val) > 0 else "`n/a`"
            st.markdown(f"**{feat}** {imp_str}  \n{desc}")

    st.markdown("---")
    st.subheader("Per-driver prediction breakdown")

    driver_id = st.selectbox(
        "Select driver",
        sorted(ACTIVE_DRIVERS),
        format_func=lambda x: DRIVER_DISPLAY.get(x, x),
    )
    hist_driver = history[history["driver_id"] == driver_id].sort_values(["season","round"])

    if len(hist_driver) > 0:
        latest       = hist_driver.iloc[-1]
        feat_list    = shap_imp["feature"].tolist()
        feat_vals    = []
        for f in feat_list[:15]:
            val      = latest.get(f, 0)
            shap_val = shap_imp[shap_imp["feature"] == f]["shap_importance"].values
            feat_vals.append({
                "Feature":          f,
                "Driver value":     round(float(val), 3) if pd.notna(val) else 0,
                "SHAP importance":  round(float(shap_val[0]), 4) if len(shap_val) > 0 else 0,
            })
        feat_df = pd.DataFrame(feat_vals).sort_values("SHAP importance", ascending=False)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                feat_df, x="SHAP importance", y="Feature",
                orientation="h", color="SHAP importance",
                color_continuous_scale="RdBu_r",
                title=f"Feature breakdown — {DRIVER_DISPLAY.get(driver_id, driver_id)}",
            )
            fig.update_layout(
                yaxis={"categoryorder": "total ascending"},
                showlegend=False, height=450,
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.dataframe(feat_df, hide_index=True, use_container_width=True)

        st.subheader(f"ELO history — {DRIVER_DISPLAY.get(driver_id, driver_id)}")
        hist_driver = hist_driver.reset_index(drop=True)
        hist_driver["Race #"] = range(1, len(hist_driver) + 1)
        fig2 = px.line(
            hist_driver, x="Race #", y="elo",
            title="ELO rating over career (higher = stronger)",
        )
        fig2.add_hline(y=1500, line_dash="dash", annotation_text="Baseline (1500)")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info(f"No historical data for {DRIVER_DISPLAY.get(driver_id, driver_id)} "
                f"— this is a new driver with a synthetic baseline.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — Driver comparison
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Driver comparison":
    st.title("📊 Driver comparison")

    selected = st.multiselect(
        "Select drivers to compare",
        sorted(ACTIVE_DRIVERS),
        default=["max_verstappen","norris","piastri","russell","leclerc"],
        format_func=lambda x: DRIVER_DISPLAY.get(x, x),
    )

    if selected:
        filtered = preds[preds["driver_id"].isin(selected)].copy()
        filtered["Driver"] = filtered["driver_id"].map(DRIVER_DISPLAY).fillna(filtered["driver_id"])

        col1, col2 = st.columns(2)
        with col1:
            avg = (filtered.groupby("Driver")["pred_position"]
                           .mean().reset_index().sort_values("pred_position"))
            fig = px.bar(
                avg, x="Driver", y="pred_position", color="Driver",
                title="Avg predicted position — full 2026 season (lower = better)",
                labels={"pred_position": "Avg position"},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            avg2 = (filtered.groupby("Driver")["podium_prob"]
                            .mean().reset_index()
                            .sort_values("podium_prob", ascending=False))
            fig2 = px.bar(
                avg2, x="Driver", y="podium_prob", color="Driver",
                title="Avg podium probability — full 2026 season",
                labels={"podium_prob": "Podium prob"},
            )
            fig2.update_yaxes(tickformat=".0%")
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        # Per-circuit heatmap
        pivot = filtered.pivot_table(
            index="Driver", columns="circuit",
            values="pred_position", aggfunc="mean",
        )
        fig3 = px.imshow(
            pivot, color_continuous_scale="RdYlGn_r",
            title="Predicted position by circuit (lower/greener = better)",
            aspect="auto",
        )
        fig3.update_layout(height=350)
        st.plotly_chart(fig3, use_container_width=True)

        # ELO history
        st.subheader("ELO rating history")
        hist_f = history[history["driver_id"].isin(selected)].copy()
        hist_f["Driver"]   = hist_f["driver_id"].map(DRIVER_DISPLAY).fillna(hist_f["driver_id"])
        hist_f = hist_f.sort_values(["season","round"])
        hist_f["Race #"] = hist_f.groupby("driver_id").cumcount() + 1
        fig4 = px.line(
            hist_f, x="Race #", y="elo", color="Driver",
            title="ELO rating over career — higher is stronger",
        )
        fig4.add_hline(y=1500, line_dash="dash", annotation_text="Baseline (1500)")
        st.plotly_chart(fig4, use_container_width=True)