"""
Standalone re-enrichment of Billboard chart CSVs with Discogs genres,
mapped through the updated parent-genre hierarchy (Folk now emitted for the
ambiguous "Folk, World & Country" Discogs meta-tag).

Reads:  data/billboard/billboard_<year>.csv
Writes: data/billboard/billboard_<year>_enriched.csv

Each input row has: track_title, artist_name, chart_genres, dates_seen
The output adds an `official_genres` column = pipe-separated parent genres
derived from chart_genres U Discogs genres.
"""

import os
import re
import sys
import time
import glob
import argparse
import requests
import pandas as pd
from rapidfuzz import fuzz


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

DISCOGS_TOKEN = "jlUQWgjpfrMmoDKusLpXDFRfnkTFKtYmrDiylRmb"
HEADERS_DISCOGS = {
    "User-Agent": "MyBillboardDataBot/1.0",
    "Authorization": f"Discogs token={DISCOGS_TOKEN}",
}


# ----------------------------------------------------------------------------
# String utilities
# ----------------------------------------------------------------------------

FEAT_WORDS = r"feat\.?|ft\.?|featuring"


def get_primary_artist(artist_name: str) -> str:
    delimiters = rf" (?:{FEAT_WORDS}) | & | [Xx] | , | / "
    return re.split(delimiters, artist_name, flags=re.IGNORECASE)[0].strip()


def clean_track_title(track_title: str) -> str:
    return re.sub(
        rf"\s*[\(\[](?:{FEAT_WORDS})[^\)\]]*[\)\]]",
        "", track_title, flags=re.IGNORECASE,
    ).strip()


def normalize(s: str) -> str:
    s = s.lower().replace("&", "and")
    s = re.sub(r"[-_/,]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ----------------------------------------------------------------------------
# Genre hierarchy
# ----------------------------------------------------------------------------

GENRE_HIERARCHY = {
    "Pop":        ["pop", "dance pop", "synth pop", "pop rock", "bedroom pop",
                   "electropop", "adult pop", "dream pop", "indie pop"],
    "Hip Hop":    ["hip hop", "rap", "trap", "drill", "gangsta", "conscious",
                   "pop rap", "hip hop rnb", "hardcore hip hop", "west coast",
                   "east coast", "southern hip hop"],
    "Rnb":        ["rnb", "r&b", "soul", "neo soul", "trap soul", "funk"],
    "Rock":       ["rock", "alternative", "indie rock", "pop rock",
                   "punk", "metal", "hard rock", "post-rock", "grunge"],
    "Country":    ["country", "country pop", "bro-country", "country airplay"],
    "Electronic": ["electronic", "edm", "house", "techno", "dance",
                   "dubstep", "trance", "ambient", "drum and bass"],
    "Latin":      ["latin", "reggaeton", "bachata", "salsa", "cumbia"],
    "Jazz":       ["jazz", "bossa", "swing", "big band"],
    "Classical":  ["classical", "orchestra", "symphonic", "opera"],
    "Folk":       ["folk", "acoustic", "singer-songwriter"],
    "Metal":      ["metal", "alt metal", "alternative metal"],
}

AMBIGUOUS_PARENTS = {
    "folk world and country": {"Folk", "Country"},
    "hip hop rnb": {"Hip Hop", "Rnb"},
}


def get_parent_genres(genre: str, threshold: int = 80) -> set:
    target = normalize(genre)
    if target in AMBIGUOUS_PARENTS:
        return set(AMBIGUOUS_PARENTS[target])

    target_tokens = set(target.split())

    for parent, children in GENRE_HIERARCHY.items():
        for child in children:
            child_tokens = set(normalize(child).split())
            if child_tokens and child_tokens.issubset(target_tokens):
                return {parent}

    best_score, best_parent = 0, None
    for parent, children in GENRE_HIERARCHY.items():
        for child in children:
            score = fuzz.ratio(target, normalize(child))
            if score > best_score:
                best_score, best_parent = score, parent
    return {best_parent} if best_score >= threshold else set()


def to_parent_set(genres) -> set:
    if isinstance(genres, str):
        genres = genres.split("|")
    out = set()
    for g in genres:
        if g:
            out |= get_parent_genres(g)
    return out


# ----------------------------------------------------------------------------
# Discogs
# ----------------------------------------------------------------------------

def discogs_get(url: str, params: dict, max_retries: int = 5) -> requests.Response:
    wait = 10
    res = None
    for attempt in range(max_retries):
        res = requests.get(url, params=params, headers=HEADERS_DISCOGS)
        if res.status_code == 429:
            print(f"    [rate-limited] sleeping {wait}s (attempt {attempt+1}/{max_retries})")
            time.sleep(wait)
            wait *= 2
            continue
        return res
    return res


def get_discogs_genres(track_title: str, artist_name: str) -> list:
    lead_artist = get_primary_artist(artist_name)
    clean_title = clean_track_title(track_title)
    url = "https://api.discogs.com/database/search"

    res = discogs_get(
        url,
        {
            "release_title": clean_title,
            "artist": lead_artist,
            "type": "release",
            "per_page": 1,
        },
    )
    data = res.json() if res.status_code == 200 else {}

    if not data.get("results"):
        time.sleep(1)
        res = discogs_get(
            url, {"q": f"{clean_title} {lead_artist}", "type": "release", "per_page": 1}
        )
        data = res.json() if res.status_code == 200 else {}

    results = data.get("results", [])
    return results[0].get("genre", []) if results else []


# ----------------------------------------------------------------------------
# Enrichment
# ----------------------------------------------------------------------------

def enrich_with_official_genres(path_to_csv: str, output_path: str) -> pd.DataFrame:
    df = pd.read_csv(path_to_csv)
    enriched = []

    for idx, row in df.iterrows():
        print(f"[{idx+1}/{len(df)}] {row['artist_name']} - {row['track_title']}")
        discogs = get_discogs_genres(row["track_title"], row["artist_name"])
        chart_list = str(row.get("chart_genres", "") or "").split("|")
        parents = to_parent_set([g for g in chart_list + discogs if g])
        enriched.append("|".join(sorted(parents)))
        time.sleep(1)

    df["official_genres"] = enriched
    df.to_csv(output_path, index=False)
    return df


enrich_with_official_genres("data/clean_data.csv", "data/billboard/data_only_official_genres.csv")
