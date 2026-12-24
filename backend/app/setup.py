#setup.py
from sqlalchemy.orm import Session

from backend.app.models import LaptopSetup, LaptopSpecs, Users, VideoTutorial
from backend.app.fetch import LaptopSetupCreate


def get_laptop_setup_by_user_id(db: Session, user_id: int):
    return db.query(LaptopSetup).filter(LaptopSetup.user_id == user_id).first()


def create_laptop_setup(db: Session, user: Users, laptop: LaptopSetupCreate):
    existing_setup = db.query(LaptopSetup).filter_by(user_id=user.id).with_for_update().first()
    if existing_setup:
        if (existing_setup.brand, existing_setup.model) == (laptop.brand, laptop.model):
            return existing_setup
        db.query(LaptopSpecs).filter_by(laptop_setup_id=existing_setup.id).delete()
        db.query(VideoTutorial).filter_by(laptop_setup_id=existing_setup.id).delete()
        existing_setup.brand = laptop.brand
        existing_setup.model = laptop.model
        db.commit()
        db.refresh(existing_setup)
        return existing_setup

    setup_record = LaptopSetup(
        user_id=user.id,
        brand=laptop.brand,
        model=laptop.model,
    )
    db.add(setup_record)
    db.commit()
    db.refresh(setup_record)
    return setup_record
