import requests, pandas as pd, time, os

# ── Rate-limit safe fetch ─────────────────────────────────────────────────────
def fetch_jolpica(endpoint, offset=0, retries=6, backoff=3.0):
    """
    Fetch one page from Jolpica/Ergast.
    Retries up to `retries` times on 429, doubling wait each time.
    Also waits 1.2s between every successful request to stay under rate limit.
    """
    base   = "https://api.jolpi.ca/ergast/f1"
    params = {"limit": 100, "offset": offset}
    url    = f"{base}/{endpoint}.json"
    wait   = backoff

    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429:
            print(f"    Rate limited — waiting {wait:.0f}s (attempt {attempt+1}/{retries})...")
            time.sleep(wait)
            wait *= 2
            continue
        r.raise_for_status()
        time.sleep(1.2)        # polite delay after every successful call
        return r.json()["MRData"]

    raise RuntimeError(f"Failed after {retries} retries: {url}")


def fetch_all_pages(endpoint, table_key, inner_key):
    """Fetch every page until all records are collected."""
    rows, offset = [], 0
    while True:
        data  = fetch_jolpica(endpoint, offset)
        total = int(data["total"])
        rows.extend(data[table_key][inner_key])
        offset += 100
        if offset >= total:
            break
    return rows


# ── Race results ──────────────────────────────────────────────────────────────
def get_race_results(year):
    races = fetch_all_pages(f"{year}/results", "RaceTable", "Races")
    rows  = []
    for race in races:
        for res in race["Results"]:
            rows.append({
                "season":         int(race["season"]),
                "round":          int(race["round"]),
                "circuit_id":     race["Circuit"]["circuitId"],
                "driver_id":      res["Driver"]["driverId"],
                "constructor_id": res["Constructor"]["constructorId"],
                "grid":           int(res.get("grid", 0)),
                "position":       int(res["position"]) if res["position"].isdigit() else None,
                "points":         float(res["points"]),
                "laps":           int(res["laps"]),
                "status":         res["status"],
            })
    return pd.DataFrame(rows)


# ── Qualifying ────────────────────────────────────────────────────────────────
def get_qualifying(year):
    races = fetch_all_pages(f"{year}/qualifying", "RaceTable", "Races")
    rows  = []
    for race in races:
        for q in race.get("QualifyingResults", []):
            rows.append({
                "season":         int(race["season"]),
                "round":          int(race["round"]),
                "driver_id":      q["Driver"]["driverId"],
                "constructor_id": q["Constructor"]["constructorId"],
                "quali_position": int(q["position"]),
                "q1": q.get("Q1"), "q2": q.get("Q2"), "q3": q.get("Q3"),
            })
    return pd.DataFrame(rows)


# ── Per-round standings ───────────────────────────────────────────────────────
def get_season_rounds(year):
    """Return sorted list of round numbers that actually have race results."""
    races = fetch_all_pages(f"{year}/results", "RaceTable", "Races")
    return sorted({int(r["round"]) for r in races})


def _safe_int(val, default=99):
    """Parse position safely — some early API entries use 'positionText' only."""
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def get_driver_standings(year):
    """Fetch driver standings after every completed round in the season."""
    rounds = get_season_rounds(year)
    rows   = []
    print(f"  {year}: fetching {len(rounds)} rounds of driver standings...")
    for rnd in rounds:
        try:
            data    = fetch_jolpica(f"{year}/{rnd}/driverStandings")
            entries = data["StandingsTable"]["StandingsLists"]
            if not entries:
                continue
            for entry in entries:
                for s in entry["DriverStandings"]:
                    rows.append({
                        "season":     int(entry["season"]),
                        "round":      int(entry["round"]),
                        "driver_id":  s["Driver"]["driverId"],
                        "drv_points": float(s["points"]),
                        "drv_pos":    _safe_int(s.get("position") or s.get("positionText")),
                        "drv_wins":   _safe_int(s.get("wins", 0), default=0),
                    })
        except Exception as e:
            print(f"    Skipped {year} R{rnd} driver standings: {e}")
    return pd.DataFrame(rows)


def get_constructor_standings(year):
    """Fetch constructor standings after every completed round in the season."""
    rounds = get_season_rounds(year)
    rows   = []
    print(f"  {year}: fetching {len(rounds)} rounds of constructor standings...")
    for rnd in rounds:
        try:
            data    = fetch_jolpica(f"{year}/{rnd}/constructorStandings")
            entries = data["StandingsTable"]["StandingsLists"]
            if not entries:
                continue
            for entry in entries:
                for s in entry["ConstructorStandings"]:
                    rows.append({
                        "season":         int(entry["season"]),
                        "round":          int(entry["round"]),
                        "constructor_id": s["Constructor"]["constructorId"],
                        "con_points":     float(s["points"]),
                        "con_pos":        _safe_int(s.get("position") or s.get("positionText")),
                    })
        except Exception as e:
            print(f"    Skipped {year} R{rnd} constructor standings: {e}")
    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    years = range(2018, 2026)

    print("Fetching race results...")
    df = pd.concat([get_race_results(y) for y in years])
    df.to_csv("data/raw/results.csv", index=False)
    print(f"  {len(df)} rows saved to results.csv\n")

    print("Fetching qualifying...")
    df = pd.concat([get_qualifying(y) for y in years])
    df.to_csv("data/raw/qualifying.csv", index=False)
    print(f"  {len(df)} rows saved to qualifying.csv\n")

    print("Fetching driver standings (per-round — ~8 mins due to rate limiting)...")
    df = pd.concat([get_driver_standings(y) for y in years])
    df.to_csv("data/raw/driver_standings.csv", index=False)
    print(f"  {len(df)} rows saved to driver_standings.csv")
    print(f"  Rounds per season:\n{df.groupby('season')['round'].nunique().to_string()}\n")

    print("Fetching constructor standings (per-round — ~8 mins)...")
    df = pd.concat([get_constructor_standings(y) for y in years])
    df.to_csv("data/raw/constructor_standings.csv", index=False)
    print(f"  {len(df)} rows saved to constructor_standings.csv")
    print(f"  Rounds per season:\n{df.groupby('season')['round'].nunique().to_string()}\n")

    print("All raw data downloaded!")
