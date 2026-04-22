import re
import time
from datetime import date, timedelta

import billboard
import pandas as pd
import requests
from rapidfuzz import fuzz

DISCOGS_TOKEN = "jlUQWgjpfrMmoDKusLpXDFRfnkTFKtYmrDiylRmb"

SONG_CHARTS = {
    "pop":            "pop-songs",
    "hip_hop":        "rap-song",
    "country":        "country-songs",
    "rnb":            "r-and-b-songs",
    "hip_hop_rnb":    "r-b-hip-hop-songs",
    "rock":           "rock-songs",
    "latin":          "latin-songs",
    "electronic":     "dance-electronic-songs",
    "alternative":    "alternative-songs",
    "hard_rock":      "hot-hard-rock-songs",
    "adult_pop":      "adult-pop-songs",
    "country_airplay": "country-airplay",
}


def _discogs_get(url, params, headers, max_retries=5):
    """GET with automatic retry on 429 rate-limit responses."""
    wait = 10
    for attempt in range(max_retries):
        res = requests.get(url, params=params, headers=headers)
        if res.status_code == 429:
            print(f"    [rate-limited] sleeping {wait}s (attempt {attempt+1}/{max_retries})")
            time.sleep(wait)
            wait *= 2
            continue
        return res
    return res


def get_discogs_genres(track_title, artist_name):
    headers = {
        'User-Agent': 'MyBillboardDataBot/1.0',
        'Authorization': f'Discogs token={DISCOGS_TOKEN}'
    }

    lead_artist = re.split(r' [Ff]eat\.| [Ff]eaturing| & | \+ ', artist_name)[0].strip()
    clean_title = re.sub(r'\(feat\..*?\)', '', track_title, flags=re.IGNORECASE).strip()

    url = "https://api.discogs.com/database/search"
    params = {
        "release_title": clean_title,
        "artist": lead_artist,
        "type": "release",
        "per_page": 1
    }

    res = _discogs_get(url, params, headers)
    data = res.json() if res.status_code == 200 else {}

    if not data.get('results'):
        time.sleep(1)
        params = {
            "q": f"{clean_title} {lead_artist}",
            "type": "release",
            "per_page": 1
        }
        res = _discogs_get(url, params, headers)
        data = res.json() if res.status_code == 200 else {}

    results = data.get('results', [])
    if results:
        return results[0].get('genre', [])
    return []


def fetch_billboard_chart(genre: str, chart_name: str, date: str, top_n: int = 50) -> pd.DataFrame:
    try:
        chart = billboard.ChartData(chart_name, date=date)
    except Exception as e:
        print(f"    Error fetching {chart_name} on {date}: {e}")
        return pd.DataFrame()

    rows = [{
        "genre":       genre,
        "chart_date":  date,
        "track_title": entry.title,
        "artist_name": entry.artist
    } for entry in chart[:top_n]]

    return pd.DataFrame(rows)


def fetch_billboard_charts(dates: list, top_n: int = 50) -> pd.DataFrame:
    all_rows = []

    for date in dates:
        print(f"\n=== {date} ===")
        for genre, chart_name in SONG_CHARTS.items():
            print(f"  Fetching {genre}...", end=" ")
            df = fetch_billboard_chart(genre, chart_name, date, top_n)
            if not df.empty:
                print(f"{len(df)} songs")
                all_rows.append(df)
            else:
                print("no data")
            time.sleep(1)

    if not all_rows:
        return pd.DataFrame()

    df_all = pd.concat(all_rows, ignore_index=True)

    df_agg = (
        df_all.groupby(["track_title", "artist_name"])
        .agg(
            chart_genres=("genre", lambda x: "|".join(sorted(set(x)))),
            dates_seen=("chart_date", lambda x: "|".join(sorted(set(x))))
        )
        .reset_index()
    )

    print(f"\nRaw rows     : {len(df_all)}")
    print(f"Unique songs : {len(df_agg)}")

    return df_agg


def normalize(s: str) -> str:
    s = s.lower().replace("&", "and")
    s = re.sub(r"[-_/]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def canonicalize(genre: str) -> str:
    return normalize(genre).title()


def same_genre(s1: str, s2: str) -> bool:
    return fuzz.ratio(normalize(s1), normalize(s2)) >= 85


def merge_genres(billboard_genres: str, discogs_genres: list) -> str:
    merged = [canonicalize(g) for g in billboard_genres.split("|") if g]
    for dg in discogs_genres:
        dg_canon = canonicalize(dg)
        if not any(same_genre(dg_canon, bg) for bg in merged):
            merged.append(dg_canon)
    return "|".join(merged)


def enrich_genres(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    enriched = []
    for idx, row in df.iterrows():
        print(f"[{idx+1}/{len(df)}] {row['artist_name']} - {row['track_title']}")
        discogs_genres = get_discogs_genres(row["track_title"], row["artist_name"])
        enriched.append(merge_genres(row["chart_genres"], discogs_genres))
        time.sleep(1)
    df["merged_genres"] = enriched
    return df


def get_saturdays_for_year(year: int, n_dates: int = 4) -> list:
    d = date(year, 1, 1)
    while d.weekday() != 5:
        d += timedelta(days=1)

    saturdays = []
    while d.year == year:
        saturdays.append(d)
        d += timedelta(days=7)

    step = len(saturdays) // n_dates
    return [saturdays[i * step].isoformat() for i in range(n_dates)]


def fetch_all_years(start_year, end_year, n_dates_per_year, top_n, output_dir) -> pd.DataFrame:
    all_years = []
    for year in range(start_year, end_year + 1):
        try:
            print(f"=== {year} ===")
            dates = get_saturdays_for_year(year, n_dates_per_year)
            df_year = fetch_billboard_charts(dates, top_n)
            df_year.to_csv(f"{output_dir}/billboard_{year}.csv", index=False)
            if not df_year.empty:
                all_years.append(df_year)
        except Exception as e:
            print(f"[{year}] ERROR: {e}")

    if all_years:
        df_combined = pd.concat(all_years, ignore_index=True)
        df_combined.to_csv(f"{output_dir}/billboard_all_years.csv", index=False)
        print(f"\nGrand total: {len(df_combined)} songs across {end_year - start_year + 1} years")
        return df_combined
    return pd.DataFrame()
