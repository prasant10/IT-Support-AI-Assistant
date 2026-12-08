import logging
from pathlib import Path

def get_logger(name="it_support_agent"):
    Path("logs").mkdir(exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        for handler in [logging.FileHandler("logs/app.log", encoding="utf-8"), logging.StreamHandler()]:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger
