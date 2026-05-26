# CSC_43M02 MODAL - How Critics, Listeners, Ears and Words Disagree About Music

Looks at Billboard hits through four lenses: official genres vs. user-defined tags, sonic similarity (CLAP audio embeddings), valence, lyrical topics (zero-shot classification), and artist influence (Wikidata).

## Setup

```bash
pip install -r requirements.txt
```

API keys (set as constants at the top of the notebook):

- `DISCOGS_TOKEN` - required ([discogs.com/settings/developers](https://www.discogs.com/settings/developers)). 
- `LASTFM_API_KEY` - required ([last.fm/api/account/create](https://www.last.fm/api/account/create))

No key needed for MusicBrainz, LrcLib, Deezer, Wikidata, or HuggingFace model downloads.
Do not forget to set your email too.

## Running

The notebook splits into two halves: data collection and analyses. Add cells to call the data-fetching functions, run them **in order** the first time, each writes its output to `data/` and downstream cells read from there. Make sure that the files the analyses use have the same name as the ones you saved.

Data collection pipeline:

1. **Billboard** - `fetch_all_years(...)` scrapes 12 genre charts across the chosen years.
2. **Discogs enrichment** - `enrich_with_official_genres(...)` adds the `official_genres` column.
3. **User tags** - `get_complete_data(...)` queries Last.fm + MusicBrainz, normalises into the 8-parent hierarchy (Pop, Hip Hop, R&B, Rock, Country, Electronic, Latin, Folk), drops empty rows. This is the spine for everything below.
4. **Lyrics** - `fetch_song_lyrics(...)` via LrcLib.
5. **Topics** - `compute_song_topics(...)` runs DeBERTa zero-shot; `extract_most_likely_topics(...)` thresholds at 0.9; the topic-similarity graph adds edges at Jaccard $\geq$ 0.5.
6. **Audio** - `download_all_songs(...)` pulls Deezer 30-second previews; `get_embeddings(...)` runs CLAP; `build_sonic_similarity_matrix(...)` caches the pairwise matrix.
7. **Valence** - `get_all_valences(...)` runs `vibenet` on the same previews.
8. **Artist graph** - `get_all_wikidata_ids(...)` then `build_influence_matrix(...)` crawls Wikidata P737 ("influenced by").

Once `data/` is populated, the analysis cells at the bottom can be run in any order.

## Analyses

Five blocks, each producing the figures, tables and statistics that appear in the corresponding section of the report:

 **Agreement** - Jaccard between official and user genres, best-match overlap tables, per-genre precision/recall/F1.
 **Sonic similarity** - Louvain communities on the audio graph, purity vs. genres (both directions), per-song graph metrics, per-genre top songs.
 **Valence** - distributions per genre (ANOVA), trend over time (tt-test, Pearson).
 **Topic** - Louvain on the topic graph, purity vs. genres and audio, topic-genre heatmap.
 **Artist influence** - top artists by in-degree, PageRank, betweenness, eigenvector.
