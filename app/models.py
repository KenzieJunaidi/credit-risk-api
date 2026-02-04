from .database import Base

from sqlalchemy import Column, Integer, Float, DateTime
from sqlalchemy.sql import func

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    gender = Column(Integer)
    age = Column(Integer)
    limit_bal = Column(Float)
    prediction = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now())