import os
from dotenv import load_dotenv
import logging
from pathlib import Path
import sys

if getattr(sys, "frozen", False):
    APP_ROOT = Path(sys.executable).resolve().parent
    INTERNAL_ROOT = APP_ROOT / "_internal"
    RESOURCE_ROOT = INTERNAL_ROOT if INTERNAL_ROOT.exists() else APP_ROOT
else:
    APP_ROOT = Path(__file__).parent.parent
    RESOURCE_ROOT = APP_ROOT

PROJECT_ROOT = APP_ROOT
ENV = APP_ROOT / '.env'
load_dotenv(ENV, override=True)


def setup_logging():
    log_dir = PROJECT_ROOT / 'logs'
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        filename=log_dir / 'fire_detection.log',
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Also log to console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logging.getLogger().addHandler(console_handler)

# Environment variables configuration


class Config:
    RECEIVER_WHATSAPP_NUMBER = os.getenv('RECEIVER_WHATSAPP_NUMBER')
    IMGUR_CLIENT_ID = os.getenv('IMGUR_CLIENT_ID')

    PROJECT_ROOT = APP_ROOT
    MODEL_PATH = RESOURCE_ROOT / 'models' / 'best_nano_111.pt'
    VIDEO_SOURCE = RESOURCE_ROOT / 'data' / 'police_car_fire_ccvt.mp4'
    DETECTED_FIRES_DIR = APP_ROOT / 'detected_fires'

    ALERT_COOLDOWN = 45  # Seconds between alerts

    @classmethod
    def validate(cls):
        missing_vars = []
        for var in cls.__dict__:
            if not var.startswith('__') and getattr(cls, var) is None:
                missing_vars.append(var)

        if missing_vars:
            raise ValueError(
                f"Missing environment variables: {', '.join(missing_vars)}")

        # Create necessary directories
        cls.DETECTED_FIRES_DIR.mkdir(exist_ok=True)

        if not cls.VIDEO_SOURCE.exists():
            raise FileNotFoundError(
                f"Video source missing: {cls.VIDEO_SOURCE}")
