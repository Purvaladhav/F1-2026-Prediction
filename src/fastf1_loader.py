import fastf1
import pandas as pd
import os
import time

fastf1.Cache.enable_cache("data/raw/fastf1_cache")

def get_session_laps(year, round_num, session_type="R"):
    try:
        session = fastf1.get_session(year, round_num, session_type)
        session.load(telemetry=False, weather=True, messages=False)
        laps = session.laps.copy()
        laps["season"] = year
        laps["round"]  = round_num

        weather = session.weather_data
        if weather is not None and not weather.empty:
            laps["air_temp"]   = weather["AirTemp"].mean()
            laps["track_temp"] = weather["TrackTemp"].mean()
            laps["rainfall"]   = int(weather["Rainfall"].any())
            laps["wind_speed"] = weather["WindSpeed"].mean()
        else:
            laps["air_temp"] = laps["track_temp"] = laps["rainfall"] = laps["wind_speed"] = None

        keep = ["season","round","Driver","LapNumber","LapTime",
                "Sector1Time","Sector2Time","Sector3Time",
                "Compound","TyreLife","FreshTyre",
                "SpeedI1","SpeedI2","SpeedFL","SpeedST",
                "IsPersonalBest","air_temp","track_temp","rainfall","wind_speed"]
        return laps[[c for c in keep if c in laps.columns]]
    except Exception as e:
        print(f"  Skipped {year} R{round_num}: {e}")
        return pd.DataFrame()

if __name__ == "__main__":
    os.makedirs("data/raw/fastf1_cache", exist_ok=True)
    all_laps = []

    for year in range(2022, 2026):
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        rounds = schedule["RoundNumber"].tolist()
        print(f"\n{year} — {len(rounds)} rounds")

        for r in rounds:
            print(f"  Round {r}...", end=" ", flush=True)
            laps = get_session_laps(year, r)
            time.sleep(5)
            if not laps.empty:
                all_laps.append(laps)
                print("OK")
            else:
                print("skipped")

    if all_laps:
        combined = pd.concat(all_laps, ignore_index=True)
        combined.to_csv("data/raw/fastf1_laps.csv", index=False)
        print(f"\nSaved {len(combined)} rows to data/raw/fastf1_laps.csv")
    else:
        print("\nNo data collected.")