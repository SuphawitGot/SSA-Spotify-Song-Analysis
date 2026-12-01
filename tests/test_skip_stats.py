import numpy as np
import pandas as pd
import pytest

from analysis import skip_stats as ss


def make_plays(rows):
    """rows: (artist, track, tags, tempo, is_skip, hour)."""
    df = pd.DataFrame(rows, columns=["artist_name", "track_id", "tags", "tempo", "is_skip", "hour"])
    df["track_name"] = df["track_id"]
    df["is_skip"] = df["is_skip"].astype("boolean")
    df["weekday"] = 0
    df["times_played_before"] = df.groupby("track_id").cumcount()
    df["plays_last_14d"] = 0
    df["started_at"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(np.arange(len(df)), unit="D")
    return df


def test_smoothing_pulls_small_groups_toward_overall():
    keys = pd.Series(["big"] * 100 + ["tiny"] * 2)
    skips = pd.Series([False] * 80 + [True] * 20 + [True, True])
    t = ss.rate_table(keys, skips, overall=0.5, min_plays=0, prior=20)
    assert t.loc["tiny", "skip_rate"] == 1.0
    assert t.loc["tiny", "smoothed_rate"] == pytest.approx((2 + 10) / 22, abs=1e-3)
    assert t.loc["big", "smoothed_rate"] == pytest.approx((20 + 10) / 120, abs=1e-3)


def test_unlabelled_plays_are_ignored():
    plays = make_plays([("A", "a", ["x"], 100, True, 1), ("A", "a", ["x"], 100, None, 1),
                        ("A", "b", ["x"], 100, False, 1)])
    t = ss.skip_rate_by(plays, "artist_name", min_plays=0)
    assert t.loc["A", "plays"] == 2


def test_tag_weight_is_split_across_a_songs_tags():
    plays = make_plays([("A", "a", ["rock", "90s"], 100, True, 1),
                        ("A", "b", ["rock"], 100, False, 1)])
    t = ss.skip_rate_by_tag(plays, min_plays=0)
    assert t.loc["rock", "plays"] == 1.5 and t.loc["rock", "skips"] == 0.5
    assert t.loc["90s", "plays"] == 0.5
    assert t["plays"].sum() == 2  # every play counted once in total


def test_within_artist_finds_slow_songs_skipped():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        slow = i % 2 == 0
        tempo = rng.normal(85 if slow else 130, 5)
        skip = rng.random() < (0.6 if slow else 0.1)
        rows.append(("Band", f"s{i % 10}", ["rock"], tempo, skip, 12))
    plays = make_plays(rows)
    comp = ss.within_artist(plays, "Band", ["tempo"])["comparison"]
    assert comp.loc["tempo", "std_diff"] < -ss.CLEAR_DIFF
    summary = ss.within_artist_summary(plays, min_plays=10, features=["tempo"])
    assert summary.loc[0, "finding"].startswith("skipped songs have lower tempo")


def test_dayparts_cover_every_hour():
    parts = ss.daypart(pd.Series(range(24)))
    assert not pd.isna(parts).any()
    assert parts[23] == parts[0] == "night (23-06)"


def test_grid_keeps_category_order():
    plays = make_plays([("A", f"t{i}", ["x"], 100, i % 3 == 0, 12) for i in range(30)])
    cols = pd.Series(pd.Categorical(["lowest", "middle", "highest"] * 10,
                                    categories=["lowest", "middle", "highest"]), index=plays.index)
    rows = pd.Series(pd.Categorical(["day"] * 30, categories=["night", "day"]), index=plays.index)
    rates, counts = ss.skip_rate_grid(plays, rows, cols)
    assert list(rates.columns) == ["lowest", "middle", "highest"]
    assert list(rates.index) == ["night", "day"]
