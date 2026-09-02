import os
import sys
import logging
from pathlib import Path

def setup_logger(log_dir: str = "logs"):
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    log_file = log_path / "trafficvision.log"

    try:
        from loguru import logger
        logger.remove()
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            level="INFO",
            colorize=True
        )
        logger.add(
            str(log_file),
            rotation="10 MB",
            retention="1 week",
            level="DEBUG",
            enqueue=True,
            encoding="utf-8"
        )
        return logger
    except Exception:
        # Fallback to standard library logging
        std_logger = logging.getLogger("TrafficVisionAI")
        std_logger.setLevel(logging.DEBUG)
        
        if not std_logger.handlers:
            c_handler = logging.StreamHandler(sys.stdout)
            c_handler.setLevel(logging.INFO)
            f_handler = logging.FileHandler(str(log_file), encoding="utf-8")
            f_handler.setLevel(logging.DEBUG)

            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            c_handler.setFormatter(formatter)
            f_handler.setFormatter(formatter)

            std_logger.addHandler(c_handler)
            std_logger.addHandler(f_handler)

        return std_logger

app_logger = setup_logger()
