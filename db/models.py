"""Turn 2: the two tables of db\\schema.sql as SQLAlchemy classes: requests and eval_runs.

They describe tables that already exist (Supabase makes them from db\\schema.sql). The report only reads, so nothing here calls
create_all on a real database; the tests call it on a throw-away SQLite database in memory.
A Request never prints its question or its answer, because those are what visitors typed.
"""
from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, BigInteger, Boolean, DateTime, Integer, Numeric, SmallInteger, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

BigId = BigInteger().with_variant(Integer, "sqlite")  # SQLite counts up by itself only for a plain INTEGER key
Json = JSON().with_variant(JSONB, "postgresql")
Cents = Numeric(12, 5, asdecimal=False)  # plain floats: the report shows numbers, it does not do bookkeeping
Seconds = Numeric(9, 3, asdecimal=False)


class Base(DeclarativeBase):
    pass


class Request(Base):
    """One question that went through the bot."""

    __tablename__ = "requests"

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[str] = mapped_column(Text, default="app")  # app, eval, proof or check
    session: Mapped[Optional[str]] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text, default="guest")
    mode: Mapped[str] = mapped_column(Text, default="plain")  # plain or agent
    question: Mapped[Optional[str]] = mapped_column(Text)
    answer: Mapped[Optional[str]] = mapped_column(Text)
    citations: Mapped[list] = mapped_column(Json, default=list)
    steps: Mapped[list] = mapped_column(Json, default=list)
    found: Mapped[Optional[bool]] = mapped_column(Boolean)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_cents: Mapped[float] = mapped_column(Cents, default=0)
    seconds: Mapped[float] = mapped_column(Seconds, default=0)
    blocked: Mapped[str] = mapped_column(Text, default="")  # why the answer was replaced, empty when it was not
    pii_hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    injection: Mapped[bool] = mapped_column(Boolean, default=False)
    no_citation: Mapped[bool] = mapped_column(Boolean, default=False)
    thumb: Mapped[Optional[int]] = mapped_column(SmallInteger)  # 1 up, -1 down, empty when not rated
    review_note: Mapped[Optional[str]] = mapped_column(Text)
    failure_type: Mapped[Optional[str]] = mapped_column(Text)
    # added by turn 1 (the Turn 1 block of db\\schema.sql)
    model: Mapped[Optional[str]] = mapped_column(Text)
    calls: Mapped[int] = mapped_column(Integer, default=0)
    search_seconds: Mapped[float] = mapped_column(Seconds, default=0)
    queries: Mapped[list] = mapped_column(Json, default=list)
    whole_pages: Mapped[int] = mapped_column(Integer, default=0)
    pieces: Mapped[int] = mapped_column(Integer, default=0)
    search_problem: Mapped[str] = mapped_column(Text, default="")

    def __repr__(self):
        return f"<Request id={self.id} role={self.role} mode={self.mode} source={self.source}>"


class EvalRun(Base):
    """The scores of one eval run."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    tag: Mapped[str] = mapped_column(Text)
    split: Mapped[Optional[str]] = mapped_column(Text)
    partial: Mapped[bool] = mapped_column(Boolean, default=False)
    questions: Mapped[int] = mapped_column(Integer, default=0)
    settings: Mapped[dict] = mapped_column(Json, default=dict)
    scores: Mapped[dict] = mapped_column(Json, default=dict)
    cost_cents: Mapped[float] = mapped_column(Cents, default=0)

    def __repr__(self):
        return f"<EvalRun id={self.id} tag={self.tag} questions={self.questions}>"
