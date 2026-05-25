"""Multi-tenant ORM models: Organisation, RegisteredModel, AuditJob, AuditedDecision."""

import uuid
from datetime import datetime

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from storage.models import Base


class Organisation(Base):
    __tablename__ = "organisations"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4())[:8])
    name = Column(String, nullable=False)
    org_type = Column(String, nullable=False)        # platform | bank | nbfc
    api_key = Column(String, unique=True, nullable=False, default=lambda: str(uuid.uuid4()))
    contact_email = Column(String)
    webhook_url = Column(String)                     # optional; fires on high-severity anomalies
    created_at = Column(DateTime, default=datetime.utcnow)

    models = relationship("RegisteredModel", back_populates="org")
    jobs = relationship("AuditJob", back_populates="org")


class RegisteredModel(Base):
    __tablename__ = "registered_models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    org_id = Column(String, ForeignKey("organisations.id"), nullable=False)
    model_name = Column(String, nullable=False)
    model_version = Column(String, nullable=False)
    use_case = Column(String, nullable=False)        # loan | fraud | collections
    feature_names = Column(Text, nullable=False)     # JSON array
    description = Column(Text)
    registered_at = Column(DateTime, default=datetime.utcnow)

    org = relationship("Organisation", back_populates="models")
    jobs = relationship("AuditJob", back_populates="model")


class AuditJob(Base):
    __tablename__ = "audit_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    org_id = Column(String, ForeignKey("organisations.id"), nullable=False)
    model_id = Column(Integer, ForeignKey("registered_models.id"), nullable=False)
    status = Column(String, nullable=False, default="pending")  # pending|running|complete|failed
    total_records = Column(Integer)
    anomaly_count = Column(Integer)
    drift_detected = Column(Integer)     # 0 | 1
    drift_statistic = Column(Float)
    summary_narrative = Column(Text)
    submitted_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)

    org = relationship("Organisation", back_populates="jobs")
    model = relationship("RegisteredModel", back_populates="jobs")
    decisions = relationship("AuditedDecision", back_populates="job")


class AuditedDecision(Base):
    __tablename__ = "audited_decisions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(Integer, ForeignKey("audit_jobs.id"), nullable=False)
    org_id = Column(String, nullable=False)
    model_id = Column(Integer, nullable=False)
    external_ref = Column(String)           # caller's own decision ID
    features_json = Column(Text, nullable=False)
    outcome = Column(String, nullable=False)
    probability = Column(Float)
    shap_values = Column(Text)              # JSON array
    shap_expected = Column(Float)
    anomaly_type = Column(String)           # NULL | policy_violation | false_positive | geographic_bias | outlier_driver
    anomaly_reason = Column(Text)
    is_anomaly = Column(Integer, nullable=False, default=0)
    investigation_narrative = Column(Text)
    submitted_at = Column(DateTime, default=datetime.utcnow)

    job = relationship("AuditJob", back_populates="decisions")
