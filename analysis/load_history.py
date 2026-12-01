"""Spotify Extended streaming history -> a cleaned `plays` table with skip labels.

    from analysis.load_history import load_plays
    plays = load_plays("data/my_spotify_data.zip", tz="Europe/London")

`source` can be the export ZIP, the unzipped folder, one JSON file, an uploaded
file object (anything with .read() and .name, such as Streamlit's
UploadedFile), or a list of these.

Run from the repo root to label an export, save plays.parquet next to it, and
print plays to check by hand:
    .venv\\Scripts\\python -m analysis.load_history data/mock/my_spotify_data.zip --review 30
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Export files with one row per play. Older extended exports used endsong_N.json.
AUDIO_FILE = re.compile(r"(Streaming_History_Audio_.*|endsong_\d+)\.json$", re.IGNORECASE)
# The basic "Account data" export: no track IDs and no skip information.
BASIC_FILE = re.compile(r"StreamingHistory(_music_|_podcast_)?\d+\.json$", re.IGNORECASE)
MAX_UNCOMPRESSED_BYTES = 2 * 1024**3  # refuse ZIPs that would unpack to more than this

# Skip rule (documented in label_skips below)
SHORT_PLAY_MS = 30_000     # under this counts as a skip when the end reason doesn't say
NEAR_END_MS = 10_000       # pressing next this close to the end is finishing, not skipping
SKIP_REASONS = {"fwdbtn", "backbtn", "clickrow"}
STOP_REASONS = {"endplay", "logout", "unexpected-exit", "unexpected-exit-while-paused",
                "remote", "trackerror", "unknown"}
SKIP_LABELS = {"skip_button": True, "skip_flag": True, "short_play": True,
               "finished": False, "near_end": False, "long_play": False, "stopped": pd.NA}

SESSION_GAP = pd.Timedelta(minutes=30)
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

COLUMNS = ["ended_at", "started_at", "track_id", "track_name", "artist_name", "album_name",
           "ms_played", "duration_ms", "reason_start", "reason_end", "shuffle", "platform",
           "skipped_flag", "label_reason", "is_skip"]


class ExportError(ValueError):
    """The upload isn't a usable Extended streaming history export."""


# ------------------------------------------------------------------- reading

def _iter_json(source: Any) -> Iterator[tuple[str, bytes]]:
    """Yield (file name, bytes) for every JSON file in a path, folder, ZIP or file object."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            for p in sorted(path.rglob("*.json")):
                yield p.name, p.read_bytes()
            return
        if not path.exists():
            raise ExportError(f"{path} doesn't exist.")
        name, data = path.name, path.read_bytes()
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        name, data = getattr(source, "name", "upload"), source.read()

    if zipfile.is_zipfile(io.BytesIO(data)):
        yield from _iter_zip(data)
    else:
        yield Path(name).name, data


def _iter_zip(data: bytes) -> Iterator[tuple[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = [m for m in zf.infolist()
                   if not m.is_dir() and m.filename.lower().endswith(".json")
                   and "__MACOSX" not in m.filename]
        if sum(m.file_size for m in members) > MAX_UNCOMPRESSED_BYTES:
            raise ExportError("This ZIP is too large to be a Spotify export.")
        for m in sorted(members, key=lambda m: m.filename):
            yield Path(m.filename).name, zf.read(m)


def read_export(source: Any) -> pd.DataFrame:
    """Raw export rows from every Streaming_History_Audio file, unchanged."""
    sources = source if isinstance(source, (list, tuple)) else [source]
    records: list[dict] = []
    saw_basic = False
    for src in sources:
        for name, data in _iter_json(src):
            if AUDIO_FILE.search(name):
                try:
                    rows = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ExportError(f"{name} isn't valid JSON: {exc}") from exc
                if not isinstance(rows, list):
                    raise ExportError(f"{name} doesn't contain a list of plays.")
                records.extend(rows)
            elif BASIC_FILE.search(name):
                saw_basic = True
    if not records:
        if saw_basic:
            raise ExportError(
                "This is the basic Account data export, which has no track IDs or skip information. "
                "Request 'Extended streaming history' in your Spotify privacy settings instead.")
        raise ExportError("No Streaming_History_Audio_*.json files found. "
                          "Upload the ZIP from Spotify's Extended streaming history export.")
    return pd.DataFrame.from_records(records)


# ------------------------------------------------------------------ cleaning

def clean_plays(raw: pd.DataFrame) -> pd.DataFrame:
    """Song plays only (no podcasts, audiobooks or local files), renamed, sorted, deduplicated."""
    for col in ("spotify_track_uri", "ts", "ms_played"):
        if col not in raw.columns:
            raise ExportError(f"The export has no '{col}' field. Is this the Extended streaming history?")
    uri = raw["spotify_track_uri"].astype("string")
    songs = raw[uri.str.startswith("spotify:track:", na=False)]

    plays = pd.DataFrame({
        "ended_at": pd.to_datetime(songs["ts"], utc=True),
        "track_id": songs["spotify_track_uri"].str.removeprefix("spotify:track:"),
        "track_name": songs.get("master_metadata_track_name"),
        "artist_name": songs.get("master_metadata_album_artist_name"),
        "album_name": songs.get("master_metadata_album_album_name"),
        "ms_played": pd.to_numeric(songs["ms_played"], errors="coerce").fillna(0).astype("int64"),
        "reason_start": songs.get("reason_start"),
        "reason_end": songs.get("reason_end"),
        "shuffle": songs.get("shuffle"),
        "platform": songs.get("platform"),
        "skipped_flag": songs.get("skipped"),
    })
    plays["started_at"] = plays["ended_at"] - pd.to_timedelta(plays["ms_played"], unit="ms")
    plays["shuffle"] = plays["shuffle"].astype("boolean")
    plays["skipped_flag"] = plays["skipped_flag"].astype("boolean")
    plays = (plays.drop_duplicates(subset=["ended_at", "track_id", "ms_played"])
                  .sort_values("ended_at", kind="stable")
                  .reset_index(drop=True))
    return plays


def estimate_durations(plays: pd.DataFrame) -> pd.Series:
    """Track length guessed from plays that ran to the end (track_id -> ms).

    Only plays ending with 'trackdone' count, so tracks never finished get no
    estimate rather than a wrong, short one.
    """
    done = plays[plays["reason_end"] == "trackdone"]
    return done.groupby("track_id")["ms_played"].max()


def label_skips(plays: pd.DataFrame) -> pd.DataFrame:
    """Add label_reason and is_skip (True, False, or NA when the play can't be judged).

    In order, the first that applies:
      finished     reason_end is trackdone                         -> not a skip
      near_end     ended within NEAR_END_MS of the track's end     -> not a skip
      stopped      playback stopped (app closed, logout, error...) -> unknown, left out
      skip_button  next, back, or another song picked              -> skip
      skip_flag    Spotify's own skipped flag is true              -> skip
      short_play   under SHORT_PLAY_MS with no clearer reason      -> skip
      long_play    anything else                                   -> not a skip
    """
    plays = plays.copy()
    reason = plays["reason_end"].fillna("").astype(str)
    remaining = plays["duration_ms"] - plays["ms_played"]
    conditions = [
        reason.eq("trackdone"),
        remaining.le(NEAR_END_MS).fillna(False).astype(bool),
        reason.isin(STOP_REASONS),
        reason.isin(SKIP_REASONS),
        plays["skipped_flag"].fillna(False).astype(bool),
        plays["ms_played"].lt(SHORT_PLAY_MS),
    ]
    names = ["finished", "near_end", "stopped", "skip_button", "skip_flag", "short_play"]
    plays["label_reason"] = pd.Categorical(np.select(conditions, names, default="long_play"),
                                           categories=list(SKIP_LABELS))
    plays["is_skip"] = plays["label_reason"].map(SKIP_LABELS).astype("boolean")
    return plays


# ------------------------------------------------------------------- context

def _seconds(times: pd.Series) -> pd.Series:
    return (times - EPOCH) / pd.Timedelta(seconds=1)


def add_context(plays: pd.DataFrame, tz: str | None = None) -> pd.DataFrame:
    """Per-play context: local time, sessions, repeats, previous skip."""
    plays = plays.sort_values("started_at", kind="stable").reset_index(drop=True)
    local = plays["started_at"].dt.tz_convert(tz) if tz else plays["started_at"]
    plays["hour"] = local.dt.hour
    plays["weekday"] = local.dt.day_of_week  # Monday = 0
    plays["is_weekend"] = plays["weekday"] >= 5

    gap = plays["started_at"] - plays["ended_at"].shift()
    plays["session_id"] = (gap.isna() | (gap > SESSION_GAP)).cumsum() - 1
    plays["position_in_session"] = plays.groupby("session_id").cumcount()
    plays["prev_is_skip"] = plays.groupby("session_id")["is_skip"].shift().astype("boolean")

    by_track = plays.groupby("track_id")
    plays["times_played_before"] = by_track.cumcount()
    last_end = by_track["ended_at"].shift()
    plays["days_since_last_play"] = (plays["started_at"] - last_end) / pd.Timedelta(days=1)

    secs = _seconds(plays["started_at"]).to_numpy()
    window = 14 * 86_400
    recent = np.zeros(len(plays), dtype="int64")
    for idx in by_track.indices.values():  # positions of each track's plays, in time order
        t = secs[idx]
        recent[idx] = np.arange(len(t)) - np.searchsorted(t, t - window)
    plays["plays_last_14d"] = recent
    return plays


# ---------------------------------------------------------------------- API

def load_plays(source: Any, tz: str | None = None,
               durations: Mapping[str, int] | pd.Series | None = None) -> pd.DataFrame:
    """Export -> plays table with skip labels and context columns.

    tz:        the listener's time zone (e.g. "Europe/London"); the export's times are UTC.
    durations: track_id -> duration_ms from an API or the feature table. Tracks
               not in it fall back to an estimate from fully played plays.
    """
    plays = clean_plays(read_export(source))
    estimate = estimate_durations(plays)
    known = pd.Series(durations, dtype="float64") if durations is not None else pd.Series(dtype="float64")
    plays["duration_ms"] = (plays["track_id"].map(known)
                            .fillna(plays["track_id"].map(estimate))
                            .astype("Int64"))
    plays = label_skips(plays)
    plays = add_context(plays, tz)
    extra = [c for c in plays.columns if c not in COLUMNS]
    return plays[COLUMNS + extra]


def summarize(plays: pd.DataFrame) -> dict:
    labelled = plays["is_skip"].dropna()
    return {
        "plays": len(plays),
        "tracks": plays["track_id"].nunique(),
        "artists": plays["artist_name"].nunique(),
        "first_play": str(plays["started_at"].min()),
        "last_play": str(plays["ended_at"].max()),
        "labelled_plays": len(labelled),
        "skips": int(labelled.sum()),
        "skip_rate": round(float(labelled.mean()), 3) if len(labelled) else None,
        "label_reasons": plays["label_reason"].value_counts().to_dict(),
        "tracks_without_duration": int(plays.groupby("track_id")["duration_ms"].first().isna().sum()),
    }


def review_sample(plays: pd.DataFrame, n: int = 30, seed: int = 0) -> pd.DataFrame:
    """About n plays spread across every label, for checking the rule by hand."""
    reasons = plays["label_reason"].dropna().unique()
    per = max(1, n // max(1, len(reasons)))
    groups = [g.sample(min(per, len(g)), random_state=seed)
              for _, g in plays.groupby("label_reason", observed=True)]
    return pd.concat(groups).sort_values("started_at")


def _print_review(sample: pd.DataFrame, tz: str | None) -> None:
    print(f"\n{'when':16}  {'played':>13}  {'end reason':11}  {'label':11}  song")
    for row in sample.itertuples():
        when = (row.started_at.tz_convert(tz) if tz else row.started_at).strftime("%Y-%m-%d %H:%M")
        dur = "?" if pd.isna(row.duration_ms) else f"{row.duration_ms / 1000:.0f}"
        verdict = {True: "SKIP", False: "no skip"}.get(row.is_skip, "left out")
        print(f"{when}  {row.ms_played / 1000:>5.0f}s / {dur:>4}s  {str(row.reason_end):11}  "
              f"{verdict:11}  {row.artist_name} - {row.track_name}  [{row.label_reason}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Label skips in a Spotify Extended streaming history export.")
    parser.add_argument("export", type=Path, help="export ZIP, folder or JSON file")
    parser.add_argument("--tz", help="your time zone, e.g. Europe/London (default: UTC)")
    parser.add_argument("--features", type=Path, help="feature table (parquet) with duration_ms per track_id")
    parser.add_argument("--out", type=Path, help="where to save plays.parquet (default: next to the export)")
    parser.add_argument("--review", type=int, default=0, metavar="N", help="print about N plays to check by hand")
    args = parser.parse_args()

    durations = None
    if args.features:
        features = pd.read_parquet(args.features, columns=["track_id", "duration_ms"])
        durations = features.set_index("track_id")["duration_ms"]
    plays = load_plays(args.export, tz=args.tz, durations=durations)

    out = args.out or (args.export if args.export.is_dir() else args.export.parent) / "plays.parquet"
    plays.to_parquet(out, index=False)
    for key, value in summarize(plays).items():
        print(f"{key}: {value}")
    print(f"Saved {out}")
    if args.review:
        _print_review(review_sample(plays, args.review), args.tz)


if __name__ == "__main__":
    main()
