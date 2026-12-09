import json
from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from src import daily_report, pipeline
from src.data import MarketDataUnavailable
from src.market_session import ReportNotReady, completed_report_session
from src.storage import DB_PATH, load_forecasts


def utc(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    site = Path("site")
    old_report = site / "reports" / "2026-12-03.html"
    old_report.parent.mkdir(parents=True)
    old_report.write_text("<p>last good report</p>")
    (site / "index.html").write_text("<p>last good index</p>")
    (site / "daily_stats.json").write_text('[{"date":"2026-12-03","spy_close":150}]\n')
    return site


def contents(site):
    return {path.relative_to(site): path.read_bytes() for path in site.rglob("*") if path.is_file()}


@pytest.mark.parametrize(
    ("now", "message"),
    [
        ("2026-12-04T11:09:00", "has not closed"),
        ("2026-11-26T23:00:00", "not a US equity trading session"),
        ("2026-11-27T17:59:00", "has not closed"),
        ("2026-12-05T12:00:00", "not a US equity trading session"),
    ],
)
def test_closed_or_in_progress_session_does_not_fetch_or_touch_archive(archive, monkeypatch, now, message):
    before = contents(archive)

    def unexpected_fetch():
        pytest.fail("Should not fetch prices before the scheduled close or on a non-session")

    monkeypatch.setattr(pipeline, "fetch_market_data", unexpected_fetch)
    with pytest.raises(ReportNotReady, match=message):
        daily_report.publish_report(archive, now=utc(now))
    assert contents(archive) == before
    assert not DB_PATH.exists()


@pytest.mark.parametrize(
    ("now", "session"),
    [
        ("2026-12-04T21:00:00", "2026-12-04"),  # Standard time
        ("2026-07-02T20:00:00", "2026-07-02"),  # Daylight saving time
        ("2026-11-27T18:00:00", "2026-11-27"),  # 13:00 ET early close
        ("2026-12-05T01:00:00", "2026-12-04"),  # Still Friday in New York
    ],
)
def test_market_close_uses_exchange_calendar_and_new_york_date(now, session):
    assert completed_report_session(utc(now)) == pd.Timestamp(session)


@pytest.mark.parametrize("bad_close", [None, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("scheduled", [False, True])
def test_missing_or_nonfinite_current_close_does_not_publish_stale_price(archive, monkeypatch, bad_close, scheduled):
    before = contents(archive)
    close = pd.DataFrame({"SPY": [150.0], "^VIX": [16.0]}, index=pd.to_datetime(["2026-12-03"]))
    if bad_close is not None:
        close.loc[pd.Timestamp("2026-12-04")] = [bad_close, 12.0]
    monkeypatch.setattr(pipeline, "fetch_market_data", lambda: (close, close.copy(), {}))

    with pytest.raises(ReportNotReady, match="No finite SPY close"):
        daily_report.publish_report(
            archive, now=utc("2026-12-05T07:00:00" if scheduled else "2026-12-04T22:30:00"), scheduled=scheduled
        )
    assert contents(archive) == before
    assert not DB_PATH.exists()


def test_empty_provider_data_preserves_archive(archive, monkeypatch):
    before = contents(archive)

    def unavailable():
        raise MarketDataUnavailable("SPY data is unavailable")

    monkeypatch.setattr(pipeline, "fetch_market_data", unavailable)
    with pytest.raises(ReportNotReady, match="SPY data is unavailable"):
        daily_report.publish_report(archive, now=utc("2026-12-04T22:30:00"))
    assert contents(archive) == before


@pytest.mark.parametrize("scheduled", [False, True])
def test_valid_close_drives_forecast_archive_and_index_not_newer_provider_row(archive, monkeypatch, scheduled):
    dates = xcals.get_calendar("XNYS").sessions_in_range("2023-01-01", "2026-12-04")
    price = pd.Series(np.linspace(100.0, 153.0, len(dates)), index=dates)
    close = pd.DataFrame({"SPY": price, "^VIX": 16.0}, index=dates)
    ohlc = pd.DataFrame({"Close": price}, index=dates)
    close.loc[pd.Timestamp("2026-12-07")] = [999.0, 12.0]
    monkeypatch.setattr(pipeline, "fetch_market_data", lambda: (close, ohlc, {
        "source": "Fixture", "latest_observation": "2026-12-07", "missing_series": [],
    }))

    report_path = daily_report.publish_report(
        archive, now=utc("2026-12-05T07:00:00" if scheduled else "2026-12-04T22:30:00"), scheduled=scheduled
    )
    assert report_path == archive / "reports" / "2026-12-04.html"
    assert "$153.00" in report_path.read_text()
    assert "$nan" not in report_path.read_text()
    assert "2026-12-07" not in (archive / "index.html").read_text()
    assert (archive / "reports" / "2026-12-03.html").read_text() == "<p>last good report</p>"
    history = json.loads((archive / "daily_stats.json").read_text())
    assert [item["date"] for item in history] == ["2026-12-03", "2026-12-04"]
    assert history[-1]["spy_close"] == 153.0
    assert load_forecasts()[["date", "spy_close"]].iloc[0].tolist() == ["2026-12-04", 153.0]


@pytest.mark.parametrize("generated", [True, False])
@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch", None])
def test_entrypoint_signals_actions_to_deploy_only_a_generated_report(tmp_path, monkeypatch, capsys, generated, event):
    output_path = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    if event is None:
        monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    else:
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)

    def publish(*, scheduled):
        assert scheduled is (event == "schedule")
        if generated:
            return Path("site/reports/2026-12-04.html")
        raise ReportNotReady("SPY close is missing")

    monkeypatch.setattr(daily_report, "publish_report", publish)
    daily_report.main()
    assert output_path.read_text() == f"generated={str(generated).lower()}\n"
    assert ("Skipping report" in capsys.readouterr().out) is not generated


@pytest.mark.parametrize(
    ("now", "session"),
    [
        ("2026-12-08T07:48:00", "2026-12-07"),  # Delayed Monday run
        ("2026-12-09T06:55:00", "2026-12-08"),  # Delayed Tuesday run
        ("2026-12-09T22:30:00", "2026-12-09"),  # Normal post-close run
        ("2026-12-06T22:30:00", "2026-12-04"),  # Weekend
        ("2026-11-26T22:30:00", "2026-11-25"),  # Thanksgiving
        ("2026-11-27T17:59:59", "2026-11-25"),  # Just before early close
        ("2026-11-27T18:00:00", "2026-11-27"),  # At early close
    ],
)
def test_scheduled_runs_target_the_latest_completed_exchange_session(now, session):
    assert completed_report_session(utc(now), latest_completed=True) == pd.Timestamp(session)


def test_duplicate_scheduled_run_leaves_archive_and_forecasts_untouched(archive, monkeypatch):
    before = contents(archive)

    def unexpected_fetch():
        pytest.fail("A scheduled duplicate must not fetch market data")

    monkeypatch.setattr(pipeline, "fetch_market_data", unexpected_fetch)
    with pytest.raises(ReportNotReady, match="2026-12-03 report is already published"):
        daily_report.publish_report(archive, now=utc("2026-12-04T07:00:00"), scheduled=True)
    assert contents(archive) == before
    assert not DB_PATH.exists()


def test_manual_post_close_run_may_regenerate_existing_report(archive, monkeypatch):
    requested = []

    def record_session(session):
        requested.append(session)
        raise ReportNotReady("Stopped after selecting the session")

    monkeypatch.setattr(daily_report, "run_daily_update_with_indicators", record_session)
    with pytest.raises(ReportNotReady, match="Stopped after selecting the session"):
        daily_report.publish_report(archive, now=utc("2026-12-03T22:30:00"))
    assert requested == [pd.Timestamp("2026-12-03")]
