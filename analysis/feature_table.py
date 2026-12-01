"""Join song features onto plays, and report how much of the history they cover.

    from analysis.feature_table import join_features, coverage_report
    table = join_features(plays, features)
    print(coverage_report(plays, features))

`features` has one row per track_id. Any of the columns below may be missing
or empty; a feature group counts as covered for a track when at least one of
its columns has a value (for tags: a non-empty list).
"""

from __future__ import annotations

import pandas as pd

FEATURE_GROUPS = {
    "audio": ["tempo", "energy", "valence", "danceability", "acousticness", "instrumentalness",
              "speechiness", "liveness", "loudness", "key", "mode"],
    "tags": ["tags"],
    "credits": ["lead_vocalist", "songwriters", "producers"],
}
# Plays already carry these, so the feature table's copies are dropped on join.
PLAY_COLUMNS = {"track_name", "artist_name", "album_name", "spotify_track_uri", "duration_ms"}

COVERAGE_TARGET = 0.80  # share of plays with tags or audio features (Phase 3 target)


def _has_value(col: pd.Series) -> pd.Series:
    if col.dtype == object:
        return col.map(lambda v: v is not None and not (isinstance(v, float) and pd.isna(v))
                       and (not hasattr(v, "__len__") or isinstance(v, str) or len(v) > 0))
    return col.notna()


def group_coverage(features: pd.DataFrame) -> pd.DataFrame:
    """One row per track_id, one boolean column per feature group, plus `audio_or_tags`."""
    covered = pd.DataFrame(index=features["track_id"])
    for group, cols in FEATURE_GROUPS.items():
        present = [c for c in cols if c in features.columns]
        if present:
            covered[group] = pd.concat([_has_value(features[c]) for c in present], axis=1).any(axis=1).to_numpy()
        else:
            covered[group] = False
    covered["audio_or_tags"] = covered["audio"] | covered["tags"]
    return covered[~covered.index.duplicated()]


def join_features(plays: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Plays with each track's features added (left join; missing features stay empty)."""
    keep = [c for c in features.columns if c not in PLAY_COLUMNS]
    feats = features[keep].drop_duplicates("track_id")
    return plays.merge(feats, on="track_id", how="left", validate="many_to_one")


def coverage_report(plays: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Share of tracks and of plays that each feature group covers."""
    covered = group_coverage(features)
    tracks = pd.Index(plays["track_id"].unique())
    per_track = covered.reindex(tracks, fill_value=False)
    per_play = covered.reindex(plays["track_id"], fill_value=False)
    report = pd.DataFrame({
        "tracks_covered": per_track.mean(),
        "plays_covered": per_play.mean(),
    })
    report.index.name = "feature_group"
    return report.round(3)


def meets_target(report: pd.DataFrame) -> bool:
    return bool(report.loc["audio_or_tags", "plays_covered"] >= COVERAGE_TARGET)
