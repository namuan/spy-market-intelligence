from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd


class ReportNotReady(RuntimeError):
    """An expected condition that should not replace the published report."""


def completed_report_session(now: datetime, *, latest_completed: bool = False) -> pd.Timestamp:
    if now.utcoffset() is None:
        raise ValueError("Report time must be timezone-aware")
    session = pd.Timestamp(now.astimezone(ZoneInfo("America/New_York")).date())
    # NYSE's core equities calendar supplies the holidays and early closes
    # used by the regular NYSE Arca session for SPY.
    calendar = xcals.get_calendar("XNYS")
    if latest_completed:
        session = calendar.date_to_session(session, direction="previous")
        if pd.Timestamp(now) < calendar.session_close(session):
            session = calendar.previous_session(session)
        return session
    if not calendar.is_session(session):
        raise ReportNotReady(f"{session.date()} is not a US equity trading session")
    close_time = calendar.session_close(session)
    if pd.Timestamp(now) < close_time:
        raise ReportNotReady(f"The {session.date()} US equity session has not closed (scheduled close {close_time.isoformat()})")
    return session


def report_market_data(
    close: pd.DataFrame, ohlc: pd.DataFrame, session: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "SPY" in close:
        through_session = close.loc[:session]
        finite = through_session.loc[np.isfinite(through_session["SPY"])]
        if session in finite.index:
            # Auxiliary-only rows cannot advance the report or its rolling windows.
            return finite, ohlc.reindex(finite.index)
    raise ReportNotReady(f"No finite SPY close is available for the completed {session.date()} session")
