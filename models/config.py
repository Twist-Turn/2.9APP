
import os

class Config:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
    IMG_DIR = os.path.join(BASE_DIR, "static", "generated")

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)

    N_ZONES_X = 6
    N_ZONES_Y = 4
