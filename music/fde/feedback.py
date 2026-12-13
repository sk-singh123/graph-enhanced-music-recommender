"""Feedback events (likes, skips, plays) for analytics and periodic retraining.

SQLAlchemy Core keeps one code path for SQLite (local) and Postgres (hosted,
e.g. Neon/Supabase) — set ``DATABASE_URL``. Only pseudonymous session IDs are
stored; no names, emails or IP addresses.
"""
from __future__ import annotations

import datetime as dt
from typing import Literal

from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, create_engine, func, insert, select
from sqlalchemy.engine import Engine

EventType = Literal['like', 'skip', 'play', 'save']

metadata = MetaData()
events = Table(
    'feedback_events', metadata,
    Column('id', Integer, primary_key=True, autoincrement=True),
    Column('created_at', DateTime(timezone=True), nullable=False, index=True),
    Column('tenant', String(48), nullable=False, index=True),
    Column('session_id', String(64), nullable=False, index=True),
    Column('event', String(8), nullable=False),
    Column('track_id', String(64), nullable=False, index=True),
    Column('strategy', String(32)),
)


class FeedbackStore:
    def __init__(self, url: str):
        self.engine: Engine = create_engine(url, pool_pre_ping=True, future=True)
        metadata.create_all(self.engine)

    def add(self, tenant: str, session_id: str, event: str, track_id: str, strategy: str | None = None) -> None:
        with self.engine.begin() as connection:
            connection.execute(insert(events).values(created_at=dt.datetime.now(dt.UTC), tenant=tenant, session_id=session_id,
                                                     event=event, track_id=track_id, strategy=strategy))

    def summary(self, tenant: str | None = None, top: int = 10) -> dict:
        condition = (events.c.tenant == tenant) if tenant else True
        with self.engine.connect() as connection:
            counts = dict(connection.execute(select(events.c.event, func.count()).where(condition).group_by(events.c.event)).all())
            liked = connection.execute(select(events.c.track_id, func.count().label('n')).where(condition)
                                       .where(events.c.event == 'like').group_by(events.c.track_id)
                                       .order_by(func.count().desc()).limit(top)).all()
            sessions = connection.execute(select(func.count(func.distinct(events.c.session_id))).where(condition)).scalar_one()
        return {'events': counts, 'sessions': sessions, 'top_liked': [{'track_id': t, 'likes': n} for t, n in liked]}

    def likes(self, since: dt.datetime | None = None) -> list[tuple[str, str]]:
        """(session_id, track_id) pairs used as extra implicit feedback when retraining."""
        query = select(events.c.session_id, events.c.track_id).where(events.c.event.in_(['like', 'save']))
        if since:
            query = query.where(events.c.created_at >= since)
        with self.engine.connect() as connection:
            return [tuple(row) for row in connection.execute(query).all()]
