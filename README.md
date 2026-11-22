# Spotify Skip Analyzer

A personal, explainable model that learns which songs you skip and why, from your own Spotify listening history, then recommends songs you're likely to finish. A Streamlit web app lets anyone upload their own Spotify export and get the same analysis.

- Plan and decisions: [PROJECT_PLAN.md](PROJECT_PLAN.md)
- Architecture: [docs/architecture.html](docs/architecture.html) (open in a browser)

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
