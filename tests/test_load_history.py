import io
import json
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from analysis import mock_export
from analysis.feature_table import coverage_report, join_features
from analysis.load_history import ExportError, load_plays, read_export

URI = "spotify:track:{}"


def play(ts, track="A", ms=200_000, end="trackdone", skipped=False, start="trackdone", **extra):
    row = {"ts": ts, "ms_played": ms, "spotify_track_uri": URI.format(track),
           "master_metadata_track_name": f"Song {track}", "master_metadata_album_artist_name": "Band",
           "master_metadata_album_album_name": "Album", "reason_start": start, "reason_end": end,
           "shuffle": False, "skipped": skipped, "platform": "android"}
    row.update(extra)
    return row


def zip_bytes(files: dict[str, list]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, rows in files.items():
            zf.writestr(name, json.dumps(rows))
    return buf.getvalue()


def write_zip(tmp_path, rows, name="Streaming_History_Audio_2025_0.json"):
    path = tmp_path / "my_spotify_data.zip"
    path.write_bytes(zip_bytes({f"Spotify Extended Streaming History/{name}": rows}))
    return path


def test_reads_only_audio_files_from_zip(tmp_path):
    path = tmp_path / "export.zip"
    path.write_bytes(zip_bytes({
        "Spotify Extended Streaming History/Streaming_History_Audio_2025_0.json": [play("2025-01-01T10:00:00Z")],
        "Spotify Extended Streaming History/Streaming_History_Video_2025.json": [{"ts": "x"}],
        "__MACOSX/._Streaming_History_Audio_2025_0.json": [],
    }))
    assert len(read_export(path)) == 1


def test_reads_folder_and_uploaded_file_object(tmp_path):
    rows = [play("2025-01-01T10:00:00Z"), play("2025-01-01T10:04:00Z", track="B")]
    folder = tmp_path / "Spotify Extended Streaming History"
    folder.mkdir()
    (folder / "Streaming_History_Audio_2025_0.json").write_text(json.dumps(rows))
    assert len(read_export(tmp_path)) == 2

    upload = io.BytesIO(zip_bytes({"Streaming_History_Audio_2025_0.json": rows}))
    upload.name = "my_spotify_data.zip"
    assert len(load_plays(upload)) == 2


def test_basic_account_export_is_rejected_with_a_clear_message(tmp_path):
    path = tmp_path / "basic.zip"
    path.write_bytes(zip_bytes({"Spotify Account Data/StreamingHistory_music_0.json":
                                [{"endTime": "2025-01-01 10:00", "msPlayed": 1000}]}))
    with pytest.raises(ExportError, match="Extended streaming history"):
        read_export(path)


def test_drops_podcasts_and_duplicates(tmp_path):
    episode = play("2025-01-01T11:00:00Z", spotify_track_uri=None, episode_name="Ep 1")
    rows = [play("2025-01-01T10:00:00Z"), play("2025-01-01T10:00:00Z"), episode]
    assert len(load_plays(write_zip(tmp_path, rows))) == 1


def test_skip_labels(tmp_path):
    rows = [
        play("2025-01-01T10:00:00Z", ms=200_000),                                       # finished, sets A = 200 s
        play("2025-01-01T10:10:00Z", ms=8_000, end="fwdbtn", skipped=True),            # early next
        play("2025-01-01T10:20:00Z", ms=196_000, end="fwdbtn", skipped=True),          # next 4 s before the end
        play("2025-01-01T10:30:00Z", ms=12_000, end="endplay"),                         # closed the app
        play("2025-01-01T10:40:00Z", ms=90_000, end="fwdbtn", skipped=None),           # old export, no flag
        play("2025-01-01T10:50:00Z", track="C", ms=10_000, end="weird", skipped=None),  # unknown reason, short
        play("2025-01-01T11:00:00Z", track="C", ms=120_000, end="weird", skipped=None), # unknown reason, long
    ]
    plays = load_plays(write_zip(tmp_path, rows))
    assert plays["label_reason"].astype(str).tolist() == [
        "finished", "skip_button", "near_end", "stopped", "skip_button", "short_play", "long_play"]
    assert plays["is_skip"].tolist() == [False, True, False, pd.NA, True, True, False]


def test_known_durations_override_the_estimate(tmp_path):
    rows = [play("2025-01-01T10:00:00Z", ms=150_000, end="fwdbtn", skipped=True)]
    plays = load_plays(write_zip(tmp_path, rows), durations={"A": 152_000})
    assert plays.loc[0, "label_reason"] == "near_end"


def test_context_columns(tmp_path):
    rows = [
        play("2025-01-04T10:00:00Z", ms=10_000, end="fwdbtn"),
        play("2025-01-04T10:04:00Z", track="B"),
        play("2025-01-04T13:00:00Z"),  # new session, A again
        play("2025-01-20T13:00:00Z"),  # A, 16 days later
    ]
    plays = load_plays(write_zip(tmp_path, rows), tz="Asia/Bangkok")
    assert plays["session_id"].tolist() == [0, 0, 1, 2]
    assert plays["position_in_session"].tolist() == [0, 1, 0, 0]
    assert plays["prev_is_skip"].tolist() == [pd.NA, True, pd.NA, pd.NA]
    assert plays["times_played_before"].tolist() == [0, 0, 1, 2]
    assert plays["plays_last_14d"].tolist() == [0, 0, 1, 0]
    assert plays.loc[0, "hour"] == 16  # 09:56:40 UTC start -> 16:56 in Bangkok
    assert bool(plays.loc[0, "is_weekend"])


def test_mock_export_round_trip(tmp_path):
    """Mock export -> loader: labels match what the simulated listener meant."""
    rng = np.random.default_rng(1)
    artists, tracks = mock_export.make_catalogue(rng, 30)
    end = date(2026, 1, 1)
    entries, truth = mock_export.simulate(artists, tracks, rng, plays=3_000, start=end - timedelta(days=200),
                                          end=end, utc_offset=0)
    mock_export.write_export(entries, tmp_path)
    plays = load_plays(tmp_path / mock_export.ZIP_NAME,
                       durations=tracks.set_index("track_id")["duration_ms"])

    truth = pd.DataFrame(truth)
    assert len(plays) == len(truth)
    known = truth["intended_skip"].notna().to_numpy()
    labelled = plays["is_skip"].notna().to_numpy()
    # Session-end stops are left out, except stops in the last seconds, which count as finished.
    stopped_at_end = (plays["label_reason"] == "near_end").to_numpy() & ~known
    assert (labelled == (known | stopped_at_end)).all()
    agree = plays["is_skip"].to_numpy()[known] == truth["intended_skip"].to_numpy()[known]
    assert agree.mean() == 1.0

    report = coverage_report(plays, tracks)
    assert report.loc["audio_or_tags", "plays_covered"] == 1.0
    assert report.loc["credits", "plays_covered"] == 0.0
    assert "energy" in join_features(plays, tracks).columns
