"""Generate a fake Spotify Extended streaming history export for development.

The real export can take up to 30 days to arrive. This script writes files in
the same layout and with the same fields, using a made-up catalogue of artists
and songs. Skips follow known rules (EFFECTS below), so later phases can be
built now and checked against a known answer: the analysis and the model
should rediscover these effects.

Run from the repo root:
    .venv\\Scripts\\python -m analysis.mock_export
    .venv\\Scripts\\python -m analysis.mock_export --plays 40000 --years 3 --seed 7

Writes to data/mock/ (git-ignored):
    my_spotify_data.zip                     the export, packed like Spotify's download
    Spotify Extended Streaming History/     the same JSON files, unpacked
    mock_features.parquet                   made-up song features and tags, one row per track
    plays_truth.parquet                     what each play really was (skip, finish, late next, ...)
    ground_truth.json                       the planted skip effects and summary numbers

Track IDs are random and don't exist on Spotify, so the API fetchers can't
look them up. Use mock_features.parquet in place of fetched features.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.config import DATA_DIR

EXPORT_FOLDER = "Spotify Extended Streaming History"
ZIP_NAME = "my_spotify_data.zip"
ENTRIES_PER_FILE = 15_000
BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

# Per-genre feature means. dur is in seconds.
GENRES = {
    "britpop":    dict(tags=["britpop", "rock", "90s", "guitar"], tempo=118, energy=0.72, valence=0.55, dance=0.45, acoustic=0.20, instr=0.02, loud=-6.0, dur=255),
    "indie rock": dict(tags=["indie rock", "indie", "alternative"], tempo=124, energy=0.66, valence=0.48, dance=0.50, acoustic=0.25, instr=0.08, loud=-7.0, dur=230),
    "pop":        dict(tags=["pop", "catchy"], tempo=116, energy=0.68, valence=0.62, dance=0.68, acoustic=0.18, instr=0.01, loud=-5.5, dur=200),
    "hip hop":    dict(tags=["hip hop", "rap"], tempo=95, energy=0.64, valence=0.50, dance=0.75, acoustic=0.12, instr=0.02, loud=-6.5, dur=215),
    "lo-fi":      dict(tags=["lo-fi", "beats", "study"], tempo=82, energy=0.32, valence=0.45, dance=0.62, acoustic=0.55, instr=0.80, loud=-11.0, dur=150),
    "jazz":       dict(tags=["jazz", "instrumental"], tempo=105, energy=0.35, valence=0.50, dance=0.48, acoustic=0.75, instr=0.60, loud=-12.0, dur=330),
    "edm":        dict(tags=["edm", "electronic", "dance"], tempo=128, energy=0.85, valence=0.52, dance=0.72, acoustic=0.04, instr=0.40, loud=-4.5, dur=240),
    "metal":      dict(tags=["metal", "heavy"], tempo=140, energy=0.93, valence=0.30, dance=0.35, acoustic=0.02, instr=0.10, loud=-4.0, dur=290),
}

# The planted skip behaviour: log-odds of an intended skip.
# Written to ground_truth.json so results can be checked against it.
EFFECTS = {
    "base": -1.0,
    "genre": {"britpop": -0.7, "indie rock": -0.4, "lo-fi": 0.0, "pop": 0.1,
              "jazz": 0.3, "edm": 0.6, "metal": 1.1, "hip hop": "+0.6 at the start, falling linearly to -0.4 at the end (taste drift)"},
    "hip_hop_start": 0.6,
    "hip_hop_end": -0.4,
    "artist_affinity": "minus the artist's affinity (normal, sd 0.6; top artist +1.2)",
    "energy_at_night": 1.6,   # x (energy - 0.5), local hours 23:00-05:59: energetic songs skipped
    "energy_daytime": -0.8,   # x (energy - 0.5), otherwise: calm songs skipped
    "top_artist_slow": 1.3,   # top artist's songs under 100 BPM (within-artist effect)
    "per_minute_over_4_5": 0.45,
    "shuffle": 0.4,
    "first_ever_play": 0.35,
    "repeat_14d": 0.3,        # x log(1 + plays of this track in the previous 14 days)
    "weekend": -0.2,
    "noise_sd": 0.5,          # per-play randomness the features can't explain
}

LATE_NEXT_RATE = 0.07      # finished songs where next is pressed in the last seconds
SESSION_END_STOP = 0.5     # last song of a session stopped part-way ("endplay")
NULL_SKIPPED_SHARE = 0.2   # oldest share of history has skipped = null, like old exports
PODCAST_SESSION_RATE = 0.03
TOP_ARTIST = "The Paper Lanterns"
PLAYS_PER_SESSION = 10  # measured average, used to hit --plays

ADJ = ["Paper", "Velvet", "Neon", "Silver", "Quiet", "Broken", "Golden", "Electric", "Hollow", "Midnight",
       "Crystal", "Wild", "Static", "Faded", "Northern", "Lucky", "Lonely", "Bright", "Rusty", "Cosmic",
       "Little", "Burning", "Distant", "Sleepy", "Royal"]
NOUN = ["Lanterns", "Foxes", "Engines", "Harbour", "Satellites", "Gardens", "Ghosts", "Rivers", "Machines", "Comets",
        "Pilots", "Wolves", "Echoes", "Tides", "Signals", "Orchards", "Balloons", "Mirrors", "Sparrows", "Cathedrals"]
WORDS = ["love", "night", "summer", "road", "home", "light", "rain", "fire", "dream", "heart", "city", "sky",
         "morning", "stone", "river", "ghost", "gold", "wave", "shadow", "star", "window", "letter", "train",
         "ocean", "song", "tonight", "forever", "blue", "electric", "slow"]
SHOWS = ["The Mock Daily", "Code and Coffee", "History in Ten Minutes"]
PLATFORMS = (["android", "windows", "ios", "web_player"], [0.55, 0.3, 0.1, 0.05])
# Relative chance of a session starting at each local hour.
HOUR_WEIGHTS = np.array([3, 2, 1, 0.5, 0.3, 0.3, 1, 4, 6, 4, 3, 4, 6, 6, 4, 4, 5, 7, 8, 8, 8, 7, 6, 4], dtype=float)


@dataclass
class Artist:
    name: str
    genre: str
    affinity: float
    popularity: float
    albums: list[list[int]] = field(default_factory=list)  # track indexes per album


def _spotify_id(rng: np.random.Generator) -> str:
    return "".join(BASE62[i] for i in rng.integers(0, 62, 22))


def _title(rng: np.random.Generator) -> str:
    return " ".join(rng.choice(WORDS, rng.integers(1, 4), replace=False)).title()


def _artist_names(rng: np.random.Generator, n: int) -> list[str]:
    names = [TOP_ARTIST]
    while len(names) < n:
        name = f"{rng.choice(ADJ)} {rng.choice(NOUN)}"
        name = f"The {name}" if rng.random() < 0.4 else name
        if name not in names and name.removeprefix("The ") not in names:
            names.append(name)
    return names


def make_catalogue(rng: np.random.Generator, n_artists: int) -> tuple[list[Artist], pd.DataFrame]:
    """Made-up artists and tracks with features. Artist 0 is the user's favourite (britpop)."""
    genres = list(GENRES)
    artists: list[Artist] = []
    rows: list[dict] = []
    for i, name in enumerate(_artist_names(rng, n_artists)):
        top = i == 0
        genre = "britpop" if top else str(rng.choice(genres))
        g = GENRES[genre]
        artist = Artist(name, genre, 1.2 if top else float(rng.normal(0, 0.6)), 1 / (i + 1) ** 0.6)
        offset = rng.normal(0, 0.08, 3)  # artist's own sound: energy, valence, acousticness
        n_albums = 3 if top else int(rng.integers(1, 4))
        for _ in range(n_albums):
            album_name = _title(rng)
            album: list[int] = []
            for _ in range(int(rng.integers(4, 9))):
                track_id = _spotify_id(rng)
                tempo = float(np.clip(rng.normal(g["tempo"], 18), 60, 200))
                acoustic = float(np.clip(rng.normal(g["acoustic"] + offset[2], 0.15), 0.01, 0.99))
                if top and rng.random() < 0.3:  # the favourite band's slow, acoustic songs
                    tempo, acoustic = float(rng.uniform(70, 97)), float(rng.uniform(0.5, 0.9))
                energy = float(np.clip(rng.normal(g["energy"] + offset[0], 0.12), 0.02, 0.99))
                dance = float(np.clip(rng.normal(g["dance"], 0.1), 0.05, 0.98))
                tags = list(g["tags"])
                if acoustic > 0.6:
                    tags.append("acoustic")
                if energy < 0.35:
                    tags.append("chill")
                if dance > 0.7 and energy > 0.7:
                    tags.append("party")
                album.append(len(rows))
                rows.append({
                    "track_id": track_id,
                    "spotify_track_uri": f"spotify:track:{track_id}",
                    "track_name": _title(rng),
                    "artist_name": name,
                    "album_name": album_name,
                    "genre": genre,
                    "tags": tags,
                    "duration_ms": int(np.clip(rng.normal(g["dur"], 40), 90, 600) * 1000),
                    "tempo": round(tempo, 1),
                    "energy": round(energy, 3),
                    "valence": round(float(np.clip(rng.normal(g["valence"] + offset[1], 0.18), 0.02, 0.98)), 3),
                    "danceability": round(dance, 3),
                    "acousticness": round(acoustic, 3),
                    "instrumentalness": round(float(np.clip(rng.normal(g["instr"], 0.1), 0, 0.99)), 3),
                    "loudness": round(float(rng.normal(g["loud"], 2)), 1),
                    "key": int(rng.integers(0, 12)),
                    "mode": int(rng.random() < 0.6),
                    "artist_index": i,
                    "source": "mock",
                })
            artist.albums.append(album)
        artists.append(artist)
    return artists, pd.DataFrame(rows)


def genre_effect(genre: str, progress: float) -> float:
    if genre == "hip hop":
        return EFFECTS["hip_hop_start"] + (EFFECTS["hip_hop_end"] - EFFECTS["hip_hop_start"]) * progress
    return EFFECTS["genre"][genre]


def listen_weights(artists: list[Artist], tracks: pd.DataFrame, progress: float) -> np.ndarray:
    """How likely the user is to pick each track: popular, liked artists and liked genres more often."""
    artist_w = np.array([a.popularity * math.exp(0.8 * a.affinity - 0.6 * genre_effect(a.genre, progress))
                         for a in artists])
    w = artist_w[tracks["artist_index"].to_numpy()]
    for a in artists:  # the first songs on each album are played a bit more
        for album in a.albums:
            w[album] *= 1 / np.arange(1, len(album) + 1) ** 0.5
    return w / w.sum()


def skip_logit(track: pd.Series, artist: Artist, local: datetime, progress: float,
               shuffle: bool, plays_before: int, recent: int, rng: np.random.Generator) -> float:
    z = EFFECTS["base"] + genre_effect(artist.genre, progress) - artist.affinity
    night = local.hour >= 23 or local.hour < 6
    z += (EFFECTS["energy_at_night"] if night else EFFECTS["energy_daytime"]) * (track.energy - 0.5)
    if artist.name == TOP_ARTIST and track.tempo < 100:
        z += EFFECTS["top_artist_slow"]
    z += EFFECTS["per_minute_over_4_5"] * max(0.0, track.duration_ms / 60_000 - 4.5)
    z += EFFECTS["shuffle"] * shuffle
    z += EFFECTS["first_ever_play"] * (plays_before == 0)
    z += EFFECTS["repeat_14d"] * math.log1p(recent)
    z += EFFECTS["weekend"] * (local.weekday() >= 5)
    return z + rng.normal(0, EFFECTS["noise_sd"])


def _entry(ts: datetime, ms: int, platform: str, ip: str, *, track: pd.Series | None = None,
           episode: tuple[str, str, str] | None = None, reason_start: str, reason_end: str,
           shuffle: bool, skipped: bool | None, offline: bool) -> dict:
    """One row in the exact field order of Spotify's Extended streaming history."""
    return {
        "ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform,
        "ms_played": int(ms),
        "conn_country": "ZZ",
        "ip_addr": ip,
        "master_metadata_track_name": track.track_name if track is not None else None,
        "master_metadata_album_artist_name": track.artist_name if track is not None else None,
        "master_metadata_album_album_name": track.album_name if track is not None else None,
        "spotify_track_uri": track.spotify_track_uri if track is not None else None,
        "episode_name": episode[0] if episode else None,
        "episode_show_name": episode[1] if episode else None,
        "spotify_episode_uri": episode[2] if episode else None,
        "audiobook_title": None,
        "audiobook_uri": None,
        "audiobook_chapter_uri": None,
        "audiobook_chapter_title": None,
        "reason_start": reason_start,
        "reason_end": reason_end,
        "shuffle": shuffle,
        "skipped": skipped,
        "offline": offline,
        "offline_timestamp": int(ts.timestamp() * 1000) if offline else None,
        "incognito_mode": False,
    }


def simulate(artists: list[Artist], tracks: pd.DataFrame, rng: np.random.Generator, *,
             plays: int, start: date, end: date, utc_offset: int) -> tuple[list[dict], list[dict]]:
    """Listening sessions day by day. Returns (export entries, truth rows)."""
    n_days = (end - start).days
    avg_session = 13  # mean queue length; album sessions stop at the album's end
    sessions_per_day = plays / PLAYS_PER_SESSION / n_days
    tz = timedelta(hours=utc_offset)
    null_until = start + timedelta(days=int(n_days * NULL_SKIPPED_SHARE))
    hour_p = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

    entries: list[dict] = []
    truth: list[dict] = []
    history: dict[int, deque] = defaultdict(deque)  # track index -> recent play times
    play_count: dict[int, int] = defaultdict(int)
    weights_by_month: dict[int, np.ndarray] = {}
    last_end = datetime.combine(start, datetime.min.time(), timezone.utc)

    for d in range(n_days):
        day = start + timedelta(days=d)
        progress = d / n_days
        month = d // 30
        if month not in weights_by_month:
            weights_by_month[month] = listen_weights(artists, tracks, progress)
        weights = weights_by_month[month]
        rate = sessions_per_day * (1.3 if day.weekday() >= 5 else 0.9)
        starts = sorted(
            datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
            + timedelta(hours=int(rng.choice(24, p=hour_p)), minutes=int(rng.integers(60))) - tz
            for _ in range(rng.poisson(rate))
        )
        for t in starts:
            t = max(t, last_end + timedelta(seconds=int(rng.integers(5, 120))))
            platform = str(rng.choice(PLATFORMS[0], p=PLATFORMS[1]))
            ip = f"192.0.2.{rng.integers(1, 255)}"
            offline = bool(rng.random() < 0.05)

            if rng.random() < PODCAST_SESSION_RATE:
                for _ in range(int(rng.integers(1, 3))):
                    ms = int(rng.uniform(5, 60) * 60_000)
                    t += timedelta(milliseconds=ms)
                    show = str(rng.choice(SHOWS))
                    episode = (f"{show} #{rng.integers(1, 400)}", show, f"spotify:episode:{_spotify_id(rng)}")
                    entries.append(_entry(t, ms, platform, ip, episode=episode, reason_start="clickrow",
                                          reason_end=str(rng.choice(["endplay", "trackdone"])),
                                          shuffle=False, skipped=False, offline=offline))
                last_end = t
                continue

            length = int(min(rng.geometric(1 / avg_session), 60))
            if rng.random() < 0.35:  # play an album in order
                artist_p = np.array([weights[sum(a.albums, [])].sum() for a in artists])
                artist = artists[int(rng.choice(len(artists), p=artist_p / artist_p.sum()))]
                album = artist.albums[int(rng.integers(len(artist.albums)))]
                first = 0 if rng.random() < 0.7 else int(rng.integers(len(album)))
                queue, shuffle = album[first:first + length], False
            else:  # a playlist or liked songs
                queue = [int(i) for i in rng.choice(len(tracks), size=length, p=weights)]
                shuffle = bool(rng.random() < 0.6)

            reason_start = str(rng.choice(["clickrow", "playbtn", "appload"]))
            for pos, ti in enumerate(queue):
                track = tracks.iloc[ti]
                artist = artists[track.artist_index]
                local = t + tz
                recent = history[ti]
                while recent and (t - recent[0]).days >= 14:
                    recent.popleft()
                p_skip = 1 / (1 + math.exp(-skip_logit(track, artist, local, progress, shuffle,
                                                       play_count[ti], len(recent), rng)))
                duration = int(track.duration_ms)
                if pos == len(queue) - 1 and rng.random() < SESSION_END_STOP:
                    kind, intended = "session_end", None
                    ms, reason_end, skipped = int(rng.uniform(3_000, duration)), "endplay", False
                elif rng.random() < p_skip:
                    kind, intended, skipped = "skip", True, True
                    r = rng.random()
                    if r < 0.7:
                        ms = int(1_000 + rng.exponential(9_000))
                    elif r < 0.95:
                        ms = int(rng.uniform(30_000, 0.6 * duration))
                    else:
                        ms = int(rng.uniform(0.6, 0.9) * duration)
                    ms = min(ms, duration - 10_000)
                    reason_end = "fwdbtn" if rng.random() < 0.9 else "clickrow"
                elif rng.random() < LATE_NEXT_RATE:
                    kind, intended, skipped = "late_next", False, True  # Spotify marks these skipped
                    ms, reason_end = duration - int(rng.uniform(1_000, 6_000)), "fwdbtn"
                else:
                    kind, intended, skipped = "finish", False, False
                    ms, reason_end = duration - int(rng.uniform(0, 800)), "trackdone"

                t += timedelta(milliseconds=ms)
                entries.append(_entry(t, ms, platform, ip, track=track, reason_start=reason_start,
                                      reason_end=reason_end, shuffle=shuffle,
                                      skipped=None if t.date() < null_until else skipped, offline=offline))
                truth.append({"ts": t, "spotify_track_uri": track.spotify_track_uri, "kind": kind,
                              "intended_skip": intended, "p_skip": round(p_skip, 4),
                              "plays_before": play_count[ti], "plays_last_14d": len(recent)})
                recent.append(t)
                play_count[ti] += 1
                reason_start = reason_end if reason_end in ("fwdbtn", "trackdone", "clickrow") else "clickrow"
                t += timedelta(milliseconds=int(rng.uniform(0, 1_500)))
            last_end = t
    return entries, truth


def write_export(entries: list[dict], out: Path) -> list[Path]:
    """Chronological JSON files named like Spotify's, plus the ZIP."""
    folder = out / EXPORT_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("Streaming_History_Audio_*.json"):
        old.unlink()
    entries.sort(key=lambda e: e["ts"])
    files = []
    for n, i in enumerate(range(0, len(entries), ENTRIES_PER_FILE)):
        chunk = entries[i:i + ENTRIES_PER_FILE]
        years = f"{chunk[0]['ts'][:4]}-{chunk[-1]['ts'][:4]}"
        path = folder / f"Streaming_History_Audio_{years}_{n}.json"
        path.write_text(json.dumps(chunk, indent=2, ensure_ascii=False), encoding="utf-8")
        files.append(path)
    with zipfile.ZipFile(out / ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, f"{EXPORT_FOLDER}/{path.name}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plays", type=int, default=20_000, help="approximate number of song plays")
    parser.add_argument("--years", type=float, default=2.0, help="length of the listening history")
    parser.add_argument("--artists", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--utc-offset", type=int, default=0,
                        help="the listener's time zone; the export's ts is always UTC")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "mock")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=int(args.years * 365))
    artists, tracks = make_catalogue(rng, args.artists)
    entries, truth = simulate(artists, tracks, rng, plays=args.plays, start=start, end=end,
                              utc_offset=args.utc_offset)

    args.out.mkdir(parents=True, exist_ok=True)
    files = write_export(entries, args.out)
    tracks.drop(columns="artist_index").to_parquet(args.out / "mock_features.parquet", index=False)
    truth_df = pd.DataFrame(truth)
    truth_df.to_parquet(args.out / "plays_truth.parquet", index=False)

    # How well does the plan's current skip rule match what the listener meant?
    music = [e for e in entries if e["spotify_track_uri"]]
    rule = np.array([bool(e["skipped"]) or e["reason_end"] == "fwdbtn" or e["ms_played"] < 30_000
                     for e in music])
    truth_df = truth_df.sort_values("ts", kind="stable").reset_index(drop=True)
    known = truth_df["intended_skip"].notna().to_numpy()
    intended = truth_df["intended_skip"].fillna(False).astype(bool).to_numpy()
    summary = {
        "seed": args.seed,
        "start": str(start),
        "end": str(end),
        "utc_offset_hours": args.utc_offset,
        "entries": len(entries),
        "song_plays": len(music),
        "podcast_entries": len(entries) - len(music),
        "tracks": len(tracks),
        "artists": len(artists),
        "top_artist": TOP_ARTIST,
        "skipped_is_null_before": str(start + timedelta(days=int((end - start).days * NULL_SKIPPED_SHARE))),
        "intended_skip_rate": round(float(intended[known].mean()), 3),
        "plan_rule_skip_rate": round(float(rule.mean()), 3),
        "plan_rule_agreement_with_truth": round(float((rule[known] == intended[known]).mean()), 3),
        "plays_by_kind": truth_df["kind"].value_counts().to_dict(),
    }
    (args.out / "ground_truth.json").write_text(
        json.dumps({"effects": EFFECTS, "late_next_rate": LATE_NEXT_RATE,
                    "session_end_stop_rate": SESSION_END_STOP, "summary": summary}, indent=2),
        encoding="utf-8")

    print(f"Wrote {len(entries):,} entries in {len(files)} files to {args.out}")
    for key in ("song_plays", "podcast_entries", "tracks", "intended_skip_rate",
                "plan_rule_skip_rate", "plan_rule_agreement_with_truth"):
        print(f"  {key}: {summary[key]}")


if __name__ == "__main__":
    main()
