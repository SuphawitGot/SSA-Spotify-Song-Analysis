# Spotify Skip Analyzer

A personal, explainable model that learns which songs you skip and why, from your own Spotify listening history, then recommends songs you're likely to finish. A Streamlit web app lets anyone upload their own Spotify export and get the same analysis.

- Diagrams (open in a browser): [architecture](docs/architecture.html), [plan](docs/plan.html), [workflow](docs/workflow.html)

## Setup

Requires Python 3.11+.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # then fill in your keys
```

1. Create an app at the [Spotify developer dashboard](https://developer.spotify.com/dashboard) and add `http://127.0.0.1:8888/callback` as a redirect URI.
2. Put the client ID and secret in `.env`.
3. Check that everything works (opens a browser to log in the first time):

```powershell
.venv\Scripts\python -m analysis.check_setup
```

## Your data

Request **Extended streaming history** from your Spotify account's privacy settings (it can take up to 30 days). Put the downloaded files in `data/`. Everything in `data/` and `.env` is git-ignored and never committed.

### No export yet? Use mock data

```powershell
.venv\Scripts\python -m analysis.mock_export
```

This writes a fake export to `data/mock/` in the same format as Spotify's (`my_spotify_data.zip`), plus made-up song features and `ground_truth.json`, which lists the skip patterns planted in the data. The analysis should find those patterns again. Options: `--plays`, `--years`, `--seed`, `--utc-offset`.

## Label skips

```powershell
.venv\Scripts\python -m analysis.load_history data\mock\my_spotify_data.zip --tz Europe/London --review 30
```

Saves `plays.parquet` next to the export with a skip label per play, prints a summary, and lists 30 plays across every label so you can check the rule against your memory. Run the tests with `.venv\Scripts\python -m pytest`.

## Skip analysis

```powershell
.venv\Scripts\python -m analysis.skip_stats data\mock\plays.parquet --features data\mock\mock_features.parquet
```

Prints the most-skipped and most-finished tags and artists, skip rates by time, song feature and repeats, and the within-artist comparison. The charts are in [notebooks/04_skip_analysis.ipynb](notebooks/04_skip_analysis.ipynb).

The committed notebook shows mock data. If you run it on your real export, clear its outputs before committing (`jupyter nbconvert --clear-output --inplace notebooks/04_skip_analysis.ipynb`), since the outputs would publish your listening history.
