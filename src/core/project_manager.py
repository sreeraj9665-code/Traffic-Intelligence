import json
import os
from pathlib import Path
from typing import Dict, Any, Optional
from src.utils.logger import app_logger

class ProjectManager:
    """
    Handles saving and loading TrafficVision AI project files (.tvproj),
    persisting media lists, active model selections, ROI regions, counting lines,
    filter rules, and application settings.
    """
    def __init__(self):
        self.project_path: Optional[str] = None
        self.project_name: str = "Untitled Project"
        self.data: Dict[str, Any] = {
            "version": "1.0",
            "name": self.project_name,
            "created_at": "",
            "active_model_id": "YOLOv11-S",
            "media_files": [],
            "rois": [],
            "counting_lines": [],
            "settings": {
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "device": "cuda",
                "theme": "Dark"
            }
        }

    @property
    def project_dir(self) -> str:
        """Directory containing the current project file, or "" when unsaved."""
        return os.path.dirname(self.project_path) if self.project_path else ""

    def create_new_project(self, name: str, project_dir: str) -> str:
        self.project_name = name
        filename = f"{name.lower().replace(' ', '_')}.tvproj"
        full_path = os.path.join(project_dir, filename)
        
        self.data["name"] = name
        self.data["created_at"] = str(Path(project_dir))
        self.project_path = full_path
        self.save_project()
        app_logger.info(f"Created new project: {full_path}")
        return full_path

    def save_project(self, path: Optional[str] = None) -> bool:
        save_path = path or self.project_path
        if not save_path:
            return False
            
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            self.project_path = save_path
            app_logger.info(f"Saved project to {save_path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to save project to {save_path}: {e}")
            return False

    def load_project(self, path: str) -> bool:
        if not os.path.exists(path):
            app_logger.error(f"Project file not found: {path}")
            return False
            
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            self.project_path = path
            self.project_name = self.data.get("name", "Untitled Project")
            app_logger.info(f"Successfully loaded project {self.project_name} from {path}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to load project from {path}: {e}")
            return False
