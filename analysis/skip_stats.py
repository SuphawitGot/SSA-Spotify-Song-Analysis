"""Skip statistics: which tags, artists, song features and times get skipped.

Every function takes the plays table from `load_history.load_plays`, joined
with song features by `feature_table.join_features` where features are
needed, and uses only labelled plays (`is_skip` not null).

Rates are ranked after smoothing toward the overall skip rate (a Bayesian
average), so a tag with 3 plays and 3 skips can't top the list:

    smoothed_rate = (skips + PRIOR_PLAYS * overall_rate) / (plays + PRIOR_PLAYS)

Run from the repo root:
    .venv\\Scripts\\python -m analysis.skip_stats data/mock/plays.parquet --features data/mock/mock_features.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MIN_PLAYS = 10
CLEAR_DIFF = 0.4  # |std_diff| from here up is reported as a clear within-artist difference
PRIOR_PLAYS = 20
AUDIO_FEATURES = ["tempo", "energy", "valence", "danceability", "acousticness",
                  "instrumentalness", "loudness"]
DAYPARTS = {"night (23-06)": [23, 0, 1, 2, 3, 4, 5], "morning (06-12)": range(6, 12),
            "afternoon (12-18)": range(12, 18), "evening (18-23)": range(18, 23)}
REPEAT_BINS = [-1, 0, 1, 4, 9, 24, np.inf]
REPEAT_LABELS = ["first play", "2nd", "3rd-5th", "6th-10th", "11th-25th", "26th+"]
RECENT_BINS = [-1, 0, 1, 2, 5, np.inf]
RECENT_LABELS = ["0", "1", "2", "3-5", "6+"]


# ------------------------------------------------------------------ helpers

def labelled(plays: pd.DataFrame) -> pd.DataFrame:
    """Plays with a skip label, with is_skip as a plain bool."""
    out = plays[plays["is_skip"].notna()].copy()
    out["is_skip"] = out["is_skip"].astype(bool)
    return out


def overall_rate(plays: pd.DataFrame) -> float:
    return float(labelled(plays)["is_skip"].mean())


def rate_table(keys: pd.Series, skips: pd.Series, weights: pd.Series | None = None, *,
               overall: float, min_plays: float = MIN_PLAYS, prior: float = PRIOR_PLAYS,
               sort: bool = True) -> pd.DataFrame:
    """plays, skips, skip_rate, smoothed_rate and vs_overall per key.

    weights split one play across several keys (e.g. a song with 4 tags gives
    each tag a quarter of a play), so totals still add up to the play count.
    """
    w = pd.Series(1.0, index=keys.index) if weights is None else weights.astype(float)
    df = pd.DataFrame({"key": keys, "w": w, "ws": w * skips.astype(float)})
    g = df.groupby("key", observed=True).agg(plays=("w", "sum"), skips=("ws", "sum"))
    g = g[g["plays"] >= min_plays]
    g["skip_rate"] = g["skips"] / g["plays"]
    g["smoothed_rate"] = (g["skips"] + prior * overall) / (g["plays"] + prior)
    g["vs_overall"] = g["smoothed_rate"] - overall
    if sort:
        g = g.sort_values("smoothed_rate", ascending=False)
    return g.round({"plays": 1, "skips": 1, "skip_rate": 3, "smoothed_rate": 3, "vs_overall": 3})


# ----------------------------------------------------------------- by group

def skip_rate_by(plays: pd.DataFrame, column: str, min_plays: float = MIN_PLAYS,
                 sort: bool = True) -> pd.DataFrame:
    """Skip rate per value of one column (artist_name, platform, shuffle, ...)."""
    df = labelled(plays)
    return rate_table(df[column], df["is_skip"], overall=df["is_skip"].mean(),
                      min_plays=min_plays, sort=sort).rename_axis(column)


def twin_tag_names(plays: pd.DataFrame) -> dict[str, str]:
    """Map each tag to a display name that merges tags found on exactly the same songs.

    'metal' and 'heavy' on the same set of songs both become 'metal / heavy',
    so one fact isn't listed twice.
    """
    songs = plays.drop_duplicates("track_id")
    on_songs: dict[str, set] = {}
    for track, tags in zip(songs["track_id"], songs["tags"]):
        for t in (tags if tags is not None else []):
            on_songs.setdefault(t, set()).add(track)
    groups: dict[frozenset, list[str]] = {}
    for tag, tracks in on_songs.items():
        groups.setdefault(frozenset(tracks), []).append(tag)
    return {t: " / ".join(names) for names in groups.values() for t in names}


def skip_rate_by_tag(plays: pd.DataFrame, min_plays: float = MIN_PLAYS,
                     merge_twins: bool = True) -> pd.DataFrame:
    """Skip rate per tag. A play's weight is split evenly across its song's tags."""
    df = labelled(plays)
    overall = df["is_skip"].mean()
    alias = twin_tag_names(df) if merge_twins else {}
    tagged = df[["tags", "is_skip"]].copy()
    tagged["tags"] = tagged["tags"].map(
        lambda ts: list(dict.fromkeys(alias.get(t, t) for t in ts)) if ts is not None and len(ts) else [])
    tagged = tagged[tagged["tags"].map(len) > 0]
    tagged["weight"] = 1 / tagged["tags"].map(len)
    tagged = tagged.explode("tags")
    return rate_table(tagged["tags"], tagged["is_skip"], tagged["weight"],
                      overall=overall, min_plays=min_plays).rename_axis("tag")


def skip_rate_by_bucket(plays: pd.DataFrame, feature: str, bins: int = 5) -> pd.DataFrame:
    """Skip rate across equal-count buckets (quintiles by default) of a numeric feature."""
    df = labelled(plays).dropna(subset=[feature])
    buckets = pd.qcut(df[feature], bins, duplicates="drop")
    table = rate_table(buckets, df["is_skip"], overall=df["is_skip"].mean(), min_plays=0, sort=False)
    table.index = [f"{iv.left:.3g} to {iv.right:.3g}" for iv in table.index]
    table.index.name = feature
    return table


def daypart(hour: pd.Series) -> pd.Series:
    lookup = {h: name for name, hours in DAYPARTS.items() for h in hours}
    return pd.Categorical(hour.map(lookup), categories=list(DAYPARTS), ordered=True)


def skip_rate_by_time(plays: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Skip rate by hour of day, weekday and part of the day."""
    df = labelled(plays)
    overall = df["is_skip"].mean()
    weekdays = pd.Categorical.from_codes(df["weekday"], ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    return {
        "hour": rate_table(df["hour"], df["is_skip"], overall=overall, min_plays=0,
                           sort=False).sort_index().rename_axis("hour"),
        "weekday": rate_table(pd.Series(weekdays, index=df.index), df["is_skip"], overall=overall,
                              min_plays=0, sort=False).rename_axis("weekday"),
        "daypart": rate_table(pd.Series(daypart(df["hour"]), index=df.index), df["is_skip"],
                              overall=overall, min_plays=0, sort=False).rename_axis("daypart"),
    }


def skip_rate_by_repeats(plays: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Skip rate by how often the song was played before: ever, and in the last 14 days."""
    df = labelled(plays)
    overall = df["is_skip"].mean()
    before = pd.cut(df["times_played_before"], REPEAT_BINS, labels=REPEAT_LABELS)
    recent = pd.cut(df["plays_last_14d"], RECENT_BINS, labels=RECENT_LABELS)
    return {
        "times_played_before": rate_table(before, df["is_skip"], overall=overall, min_plays=0,
                                          sort=False).rename_axis("times_played_before"),
        "plays_last_14d": rate_table(recent, df["is_skip"], overall=overall, min_plays=0,
                                     sort=False).rename_axis("plays_last_14d"),
    }


def skip_rate_grid(plays: pd.DataFrame, rows: pd.Series, cols: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Smoothed skip rate and play count for every (row, col) pair, e.g. daypart x energy."""
    df = labelled(plays)
    keys = pd.Series(list(zip(rows.loc[df.index], cols.loc[df.index])), index=df.index)
    table = rate_table(keys, df["is_skip"], overall=df["is_skip"].mean(), min_plays=0, sort=False)
    table.index = pd.MultiIndex.from_tuples(table.index)

    def order(s: pd.Series) -> list:  # keep categorical order (lowest..highest), else sort
        return list(s.cat.categories) if isinstance(s.dtype, pd.CategoricalDtype) else sorted(s.dropna().unique())

    shape = {"index": order(rows), "columns": order(cols)}
    return table["smoothed_rate"].unstack().reindex(**shape), table["plays"].unstack().reindex(**shape)


def skip_rate_over_time(plays: pd.DataFrame, freq: str = "QE", tag: str | None = None) -> pd.DataFrame:
    """Skip rate per period (quarters by default), for all plays or one tag's plays."""
    df = labelled(plays)
    if tag is not None:  # a tag, or a merged name like "metal / heavy"
        names = set(tag.split(" / "))
        df = df[df["tags"].map(lambda ts: ts is not None and any(t in names for t in ts))]
    period = df["started_at"].dt.tz_convert(None).dt.to_period(freq[0]).dt.start_time
    return rate_table(period, df["is_skip"], overall=df["is_skip"].mean(), min_plays=0,
                      sort=False).sort_index().rename_axis("period")


def top_lists(plays: pd.DataFrame, n: int = 10, min_plays: float = MIN_PLAYS) -> dict[str, pd.DataFrame]:
    """The most-skipped and most-finished tags and artists."""
    tags = skip_rate_by_tag(plays, min_plays)
    artists = skip_rate_by(plays, "artist_name", min_plays)
    return {
        "most_skipped_tags": tags.head(n),
        "most_finished_tags": tags.sort_values("smoothed_rate").head(n),
        "most_skipped_artists": artists.head(n),
        "most_finished_artists": artists.sort_values("smoothed_rate").head(n),
    }


# ------------------------------------------------------------ within artist

def within_artist(plays: pd.DataFrame, artist: str,
                  features: list[str] = AUDIO_FEATURES) -> dict[str, pd.DataFrame]:
    """Compare one artist's skipped plays with their finished plays.

    songs:      each of the artist's songs with plays, smoothed skip rate and features.
    comparison: per feature, the average on skipped vs finished plays and the
                difference in standard deviations (std_diff). |std_diff| of 0.5
                or more is a clear difference; the sign says which way.
    """
    df = labelled(plays)
    df = df[df["artist_name"] == artist]
    features = [f for f in features if f in df.columns and df[f].notna().any()]
    overall = df["is_skip"].mean()
    songs = rate_table(df["track_id"], df["is_skip"], overall=overall, min_plays=1)
    info = df.groupby("track_id")[["track_name", *features]].first()
    songs = info.join(songs, how="inner").sort_values("smoothed_rate", ascending=False)

    rows = []
    for f in features:
        skipped, finished = df.loc[df["is_skip"], f].dropna(), df.loc[~df["is_skip"], f].dropna()
        if len(skipped) < 5 or len(finished) < 5:
            continue
        sd = df[f].std()
        diff = skipped.mean() - finished.mean()
        rows.append({"feature": f, "skipped_mean": skipped.mean(), "finished_mean": finished.mean(),
                     "difference": diff, "std_diff": diff / sd if sd else np.nan})
    comparison = pd.DataFrame(rows, columns=["feature", "skipped_mean", "finished_mean", "difference", "std_diff"])
    comparison = comparison.set_index("feature")
    comparison = comparison.reindex(comparison["std_diff"].abs().sort_values(ascending=False).index).round(3)
    return {"songs": songs, "comparison": comparison}


def within_artist_summary(plays: pd.DataFrame, top_n: int = 5, min_plays: int = 50,
                          features: list[str] = AUDIO_FEATURES) -> pd.DataFrame:
    """For the most-played artists, the feature that best separates skipped from finished songs."""
    df = labelled(plays)
    counts = df["artist_name"].value_counts()
    rows = []
    for artist in counts[counts >= min_plays].head(top_n).index:
        comp = within_artist(plays, artist, features)["comparison"]
        if comp.empty:
            continue
        f, row = comp.index[0], comp.iloc[0]
        direction = "higher" if row["difference"] > 0 else "lower"
        clear = abs(row["std_diff"]) >= CLEAR_DIFF
        rows.append({"artist": artist, "plays": int(counts[artist]),
                     "skip_rate": round(float(df.loc[df["artist_name"] == artist, "is_skip"].mean()), 3),
                     "strongest_feature": f, "std_diff": row["std_diff"],
                     "finding": (f"skipped songs have {direction} {f} "
                                 f"({row['skipped_mean']:.3g} vs {row['finished_mean']:.3g})")
                                if clear else "no clear difference"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- report

def skip_report(plays: pd.DataFrame) -> dict[str, object]:
    """Everything above in one dict, for the notebook and the web app."""
    df = labelled(plays)
    report: dict[str, object] = {
        "overall": {"labelled_plays": len(df), "skips": int(df["is_skip"].sum()),
                    "skip_rate": round(float(df["is_skip"].mean()), 3)},
        **top_lists(plays),
        "by_shuffle": skip_rate_by(plays, "shuffle", min_plays=0),
        "by_platform": skip_rate_by(plays, "platform"),
        **{f"by_{k}": v for k, v in skip_rate_by_time(plays).items()},
        **{f"by_{k}": v for k, v in skip_rate_by_repeats(plays).items()},
        "within_artist": within_artist_summary(plays),
    }
    for f in AUDIO_FEATURES:
        if f in plays.columns and plays[f].notna().any():
            report[f"by_{f}"] = skip_rate_by_bucket(plays, f)
    return report


def main() -> None:
    from analysis.feature_table import join_features

    parser = argparse.ArgumentParser(description="Print skip statistics for a labelled plays table.")
    parser.add_argument("plays", type=Path, help="plays.parquet from analysis.load_history")
    parser.add_argument("--features", type=Path, help="feature table (parquet), one row per track_id")
    parser.add_argument("-n", type=int, default=8, help="rows per ranked list")
    args = parser.parse_args()

    plays = pd.read_parquet(args.plays)
    if args.features:
        plays = join_features(plays, pd.read_parquet(args.features))
    report = skip_report(plays)
    pd.set_option("display.width", 140)
    print(f"Overall: {report['overall']}\n")
    for key, value in report.items():
        if key == "overall" or not isinstance(value, pd.DataFrame) or value.empty:
            continue
        print(f"== {key.replace('_', ' ')}")
        print((value.head(args.n) if key.startswith("most_") else value).to_string(), "\n")


if __name__ == "__main__":
    main()
