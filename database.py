import hashlib
import sqlite3
from datetime import datetime

from sqlalchemy import (
    create_engine, Column, Integer, Float, String,
    Text, DateTime, ForeignKey
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DB_PATH = "database.db"
engine  = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine)
Base    = declarative_base()


# ══════════════════════════════════════════
# SQLAlchemy Models
# ══════════════════════════════════════════

class User(Base):
    __tablename__ = "users"
    id        = Column(Integer, primary_key=True, autoincrement=True)
    username  = Column(String, unique=True, nullable=False)
    password  = Column(String, nullable=False)
    full_name = Column(String, default="")
    email     = Column(String, default="")
    address   = Column(String, default="")
    records   = relationship("MedicalRecord", back_populates="user", cascade="all, delete")


class HealthData(Base):
    __tablename__ = "health_data"
    username    = Column(String, primary_key=True)
    age         = Column(Integer)
    gender      = Column(Integer)
    height      = Column(Float)
    weight      = Column(Float)
    ap_hi       = Column(Integer)
    ap_lo       = Column(Integer)
    cholesterol = Column(Integer)
    gluc        = Column(Integer)
    smoke       = Column(Integer)
    alco        = Column(Integer)
    active      = Column(Integer)
    updated_at  = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ChatHistory(Base):
    __tablename__ = "chat_history"
    id         = Column(Integer, primary_key=True, autoincrement=True)
    username   = Column(String, nullable=False)
    role       = Column(String, nullable=False)
    message    = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class MedicalRecord(Base):
    __tablename__ = "medical_records"
    id                    = Column(Integer, primary_key=True, autoincrement=True)
    user_id               = Column(Integer, ForeignKey("users.id"), nullable=False)
    username              = Column(String, nullable=False)
    date                  = Column(DateTime, default=datetime.utcnow)
    symptom_description   = Column(Text, default="")
    risk_score            = Column(Float)
    ap_hi                 = Column(Integer)
    ap_lo                 = Column(Integer)
    cholesterol           = Column(Integer)
    doctor_recommendation = Column(Text, default="")
    user = relationship("User", back_populates="records")


# ══════════════════════════════════════════
# Init
# ══════════════════════════════════════════

def init_db():
    Base.metadata.create_all(engine)
    print("✅ Database initialised (SQLAlchemy + SQLite).")


# ══════════════════════════════════════════
# Auth
# ══════════════════════════════════════════

def _hash(pw):
    return hashlib.sha256(pw.encode()).hexdigest()


def register_user(username, password, full_name="", email="", address=""):
    session = Session()
    try:
        session.add(User(
            username=username, password=_hash(password),
            full_name=full_name, email=email, address=address
        ))
        session.commit()
        return True
    except Exception:
        session.rollback()
        return False
    finally:
        session.close()


def get_user_profile(username):
    session = Session()
    try:
        u = session.query(User).filter_by(username=username).first()
        if not u:
            return None
        return {
            "username":  u.username,
            "full_name": u.full_name or "",
            "email":     u.email or "",
            "address":   u.address or "",
        }
    finally:
        session.close()


def update_user_profile(username, full_name="", email="", address=""):
    session = Session()
    try:
        u = session.query(User).filter_by(username=username).first()
        if u:
            u.full_name = full_name
            u.email     = email
            u.address   = address
            session.commit()
            return True
        return False
    finally:
        session.close()


def login_user(username, password):
    session = Session()
    try:
        return session.query(User).filter_by(
            username=username, password=_hash(password)
        ).first()
    finally:
        session.close()


def get_user_id(username):
    session = Session()
    try:
        u = session.query(User).filter_by(username=username).first()
        return u.id if u else None
    finally:
        session.close()


# ══════════════════════════════════════════
# Health data
# ══════════════════════════════════════════

def save_health_data(username, data):
    session = Session()
    try:
        row = session.query(HealthData).filter_by(username=username).first()
        if row:
            for k, v in data.items():
                setattr(row, k, v)
            row.updated_at = datetime.utcnow()
        else:
            row = HealthData(username=username, **data)
            session.add(row)
        session.commit()
    finally:
        session.close()


def get_health_data(username):
    session = Session()
    try:
        row = session.query(HealthData).filter_by(username=username).first()
        if not row:
            return None
        return {
            "username": row.username, "age": row.age, "gender": row.gender,
            "height": row.height, "weight": row.weight,
            "ap_hi": row.ap_hi, "ap_lo": row.ap_lo,
            "cholesterol": row.cholesterol, "gluc": row.gluc,
            "smoke": row.smoke, "alco": row.alco, "active": row.active,
            "updated_at": str(row.updated_at),
        }
    finally:
        session.close()


# ══════════════════════════════════════════
# Chat history
# ══════════════════════════════════════════

def save_message(username, role, message):
    session = Session()
    try:
        session.add(ChatHistory(username=username, role=role, message=message))
        session.commit()
    finally:
        session.close()


def get_chat_history(username, limit=20):
    session = Session()
    try:
        rows = (
            session.query(ChatHistory)
            .filter_by(username=username)
            .order_by(ChatHistory.created_at.desc())
            .limit(limit).all()
        )
        return [{"role": r.role, "content": r.message} for r in reversed(rows)]
    finally:
        session.close()


# ══════════════════════════════════════════
# Medical Records
# ══════════════════════════════════════════

def save_medical_record(username, risk_score, health, symptom="", recommendation=""):
    session = Session()
    try:
        uid = get_user_id(username)
        if uid is None:
            return
        if not recommendation:
            if risk_score >= 70:
                recommendation = "High risk — see a cardiologist urgently. RGGGH: 044-2530-5000 | Apollo: 1860-500-1066 | Emergency: 108."
            elif risk_score >= 30:
                recommendation = "Moderate risk — book a doctor appointment within 2 weeks. RGGGH Cardiology OPD (free): 044-2530-5000."
            else:
                recommendation = "Low risk — annual checkup at nearest Govt PHC. Maintain current healthy habits."

        session.add(MedicalRecord(
            user_id=uid,
            username=username,
            date=datetime.utcnow(),
            symptom_description=symptom,
            risk_score=round(float(risk_score), 2),
            ap_hi=health.get("ap_hi"),
            ap_lo=health.get("ap_lo"),
            cholesterol=health.get("cholesterol"),
            doctor_recommendation=recommendation,
        ))
        session.commit()
    finally:
        session.close()


def get_medical_records(username, limit=50):
    session = Session()
    chol_map = {1: "Normal", 2: "Above Normal", 3: "Well Above Normal"}
    try:
        rows = (
            session.query(MedicalRecord)
            .filter_by(username=username)
            .order_by(MedicalRecord.date.desc())
            .limit(limit).all()
        )
        return [
            {
                "id":             r.id,
                "date":           r.date.strftime("%d %b %Y, %I:%M %p"),
                "date_iso":       r.date.isoformat(),
                "symptom":        r.symptom_description or "General health check",
                "risk_score":     r.risk_score,
                "ap_hi":          r.ap_hi,
                "ap_lo":          r.ap_lo,
                "cholesterol":    chol_map.get(r.cholesterol, "?"),
                "recommendation": r.doctor_recommendation,
            }
            for r in rows
        ]
    finally:
        session.close()


def get_trend_data(username, limit=30):
    session = Session()
    try:
        rows = (
            session.query(MedicalRecord)
            .filter_by(username=username)
            .order_by(MedicalRecord.date.asc())
            .limit(limit).all()
        )
        return [
            {
                "date":        r.date.strftime("%d %b %H:%M"),
                "risk_score":  r.risk_score,
                "ap_hi":       r.ap_hi,
                "ap_lo":       r.ap_lo,
                "cholesterol": r.cholesterol,
            }
            for r in rows
        ]
    finally:
        session.close()
