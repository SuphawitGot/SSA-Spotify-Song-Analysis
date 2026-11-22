"""Spotify Web API access: auth with a cached refresh token, plus small helpers.

The first call opens a browser to log in to Spotify. The token (including the
refresh token) is cached in data/.spotify_token_cache, so later runs don't ask
again. spotipy refreshes the 1-hour access token automatically.
"""

import spotipy
from spotipy.oauth2 import SpotifyOAuth

from analysis.config import DATA_DIR, require

SCOPES = ["user-read-recently-played", "playlist-modify-private"]
TOKEN_CACHE = DATA_DIR / ".spotify_token_cache"


def get_client() -> spotipy.Spotify:
    DATA_DIR.mkdir(exist_ok=True)
    auth = SpotifyOAuth(
        client_id=require("SPOTIFY_CLIENT_ID"),
        client_secret=require("SPOTIFY_CLIENT_SECRET"),
        redirect_uri=require("SPOTIFY_REDIRECT_URI"),
        scope=" ".join(SCOPES),
        cache_handler=spotipy.CacheFileHandler(cache_path=str(TOKEN_CACHE)),
        open_browser=True,
    )
    return spotipy.Spotify(auth_manager=auth, retries=3, status_retries=3, backoff_factor=0.5)


def recently_played(sp: spotipy.Spotify, limit: int = 50) -> list[dict]:
    """Last `limit` played tracks (Spotify caps this at 50), newest first."""
    items = sp.current_user_recently_played(limit=limit)["items"]
    return [
        {
            "played_at": item["played_at"],
            "track_id": item["track"]["id"],
            "track_name": item["track"]["name"],
            "artist_name": ", ".join(a["name"] for a in item["track"]["artists"]),
            "album_name": item["track"]["album"]["name"],
            "duration_ms": item["track"]["duration_ms"],
        }
        for item in items
    ]
