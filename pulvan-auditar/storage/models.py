"""Storage models and database helpers for Pulvan Auditar."""

import os

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import func

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./storage.db")
# Railway provides postgres:// but SQLAlchemy requires postgresql+psycopg2://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)

# SQLite needs check_same_thread=False; Postgres does not accept it
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

Base = declarative_base()
engine = create_engine(DATABASE_URL, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class CreditDecision(Base):
    __tablename__ = "credit_decision"

    id = Column(Integer, primary_key=True, index=True)
    applicant_name = Column(String, nullable=False)
    income = Column(Float, nullable=False)
    credit_score = Column(Integer, nullable=False)
    age = Column(Integer, nullable=False)
    existing_debt = Column(Float, nullable=False)
    approved = Column(Integer, nullable=False)
    probability = Column(Float, nullable=False)
    explanation = Column(Text)
    decision_date = Column(DateTime(timezone=True), server_default=func.now())


def init_db() -> None:
    """Initialize the SQLite database and create all tables."""
    import storage.tenant_models  # noqa: F401 — registers tenant ORM classes with Base
    Base.metadata.create_all(bind=engine)
    # Add columns that may not exist in older DBs (SQLite ALTER TABLE is limited)
    with engine.connect() as conn:
        try:
            conn.execute(__import__("sqlalchemy").text("ALTER TABLE organisations ADD COLUMN webhook_url TEXT"))
            conn.commit()
        except Exception:
            pass  # column already exists


def get_session():
    """Create a new SQLAlchemy session for decision persistence."""
    return SessionLocal()
