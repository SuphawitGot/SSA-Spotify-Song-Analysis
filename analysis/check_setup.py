"""Phase 1 check: print your 50 most recently played tracks.

Run from the repo root:
    .venv\\Scripts\\python -m analysis.check_setup
"""

from analysis.spotify_client import get_client, recently_played


def main() -> None:
    sp = get_client()
    me = sp.current_user()
    tracks = recently_played(sp)
    print(f"Logged in as {me.get('display_name') or me['id']}. Last {len(tracks)} plays:\n")
    for i, t in enumerate(tracks, 1):
        minutes, seconds = divmod(t["duration_ms"] // 1000, 60)
        print(f"{i:>2}. {t['played_at'][:16].replace('T', ' ')}  {t['artist_name']} - {t['track_name']} ({minutes}:{seconds:02d})")


if __name__ == "__main__":
    main()
