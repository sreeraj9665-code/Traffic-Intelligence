import os
import json
import urllib.request
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from src.utils.logger import app_logger

class ModelManager:
    """
    Dynamically scans Hugging Face repository iisc-aim/UVH-26
    to detect available models (YOLOv11, RT-DETRv2, DAMO-YOLO and future models),
    manages downloads, verification, local caching, and switching active models.
    """
    REPO_ID = "iisc-aim/UVH-26"
    BASE_HF_URL = f"https://huggingface.co/{REPO_ID}"

    def __init__(self, cache_dir: str = "models_cache"):
        self.cache_dir = Path(cache_dir)
        self.weights_dir = self.cache_dir / "weights"
        self.configs_dir = self.cache_dir / "configs"
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        
        self.models: Dict[str, Dict[str, Any]] = {}
        self.active_model_id: Optional[str] = None
        self.refresh_model_registry()

    def refresh_model_registry(self, force_online: bool = False) -> List[Dict[str, Any]]:
        """
        Queries HF API / tree or falls back to standard repository specs
        to list all detected models.
        Uses local catalog instantly by default to avoid blocking application startup.
        """
        if self.models and not force_online:
            return list(self.models.values())

        repo_tree = []
        if force_online:
            app_logger.info("Scanning HF model repository iisc-aim/UVH-26 online...")
            repo_tree = self._fetch_hf_repo_tree()

        
        # Base known catalog with detailed metadata
        catalog = {
            "YOLOv11-S": {
                "id": "YOLOv11-S",
                "name": "YOLOv11 Small (UVH-26)",
                "architecture": "YOLOv11",
                "version": "v1.0",
                "weight_path": "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
                "config_path": "configs/yolov11_s.yml",
                "size_bytes": 57142241,
                "inference_speed": "High (~120 FPS)",
                "description": "Fast and lightweight YOLOv11 model fine-tuned on UVH-26 Indian traffic dataset.",
            },
            "YOLOv11-X": {
                "id": "YOLOv11-X",
                "name": "YOLOv11 Extra Large (UVH-26)",
                "architecture": "YOLOv11",
                "version": "v1.0",
                "weight_path": "weights/YOLOv11-X/UVH-26-MV-YOLOv11-X.pt",
                "config_path": "configs/yolov11_x.yml",
                "size_bytes": 342462295,
                "inference_speed": "Medium (~55 FPS)",
                "description": "High accuracy YOLOv11 extra-large model for complex Indian traffic conditions.",
            },
            "RT-DETRv2-S": {
                "id": "RT-DETRv2-S",
                "name": "RT-DETRv2 Small (UVH-26)",
                "architecture": "RT-DETRv2",
                "version": "v2.0",
                "weight_path": "weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth",
                "config_path": "configs/rtdetrv2_s.yaml",
                "size_bytes": 322689901,
                "inference_speed": "Medium (~45 FPS)",
                "description": "Real-Time Detection Transformer small variant for dense traffic scenarios.",
            },
            "RT-DETRv2-X": {
                "id": "RT-DETRv2-X",
                "name": "RT-DETRv2 Extra Large (UVH-26)",
                "architecture": "RT-DETRv2",
                "version": "v2.0",
                "weight_path": "weights/RT-DETRv2-X/UVH-26-MV-RT-DETRv2-X.pth",
                "config_path": "configs/rtdetrv2_x.yaml",
                "size_bytes": 1225742597,
                "inference_speed": "Standard (~25 FPS)",
                "description": "State-of-the-art Real-Time Transformer extra-large for maximum precision.",
            },
            "DAMO-YOLO-T": {
                "id": "DAMO-YOLO-T",
                "name": "DAMO-YOLO Tiny (UVH-26)",
                "architecture": "DAMO-YOLO",
                "version": "v1.0",
                "weight_path": "weights/DAMO-YOLO-T/UVH-26-MV-DAMO-YOLO-T.pth",
                "config_path": "configs/damo_yolo_t.yml",
                "size_bytes": 69310373,
                "inference_speed": "High (~90 FPS)",
                "description": "Efficient Neural Architecture Search (MAE-NAS) tiny model for edge deployment.",
            },
            "DAMO-YOLO-L": {
                "id": "DAMO-YOLO-L",
                "name": "DAMO-YOLO Large (UVH-26)",
                "architecture": "DAMO-YOLO",
                "version": "v1.0",
                "weight_path": "weights/DAMO-YOLO-L/UVH-26-MV-DAMO-YOLO-L.pth",
                "config_path": "configs/damo_yolo_l.yml",
                "size_bytes": 347551915,
                "inference_speed": "Medium (~40 FPS)",
                "description": "Large DAMO-YOLO model leveraging RepConv structural re-parameterization.",
            }
        }

        # Dynamically discover any future models present in HF repo tree
        for item in repo_tree:
            path = item.get("path", "")
            if path.startswith("weights/") and (path.endswith(".pt") or path.endswith(".pth")):
                parts = path.split("/")
                if len(parts) >= 3:
                    model_folder = parts[1]  # e.g., YOLOv12-X if added in future
                    if model_folder not in catalog:
                        arch = model_folder.split("-")[0] if "-" in model_folder else model_folder
                        catalog[model_folder] = {
                            "id": model_folder,
                            "name": f"{model_folder} (UVH-26)",
                            "architecture": arch,
                            "version": "v1.0",
                            "weight_path": path,
                            "config_path": f"configs/{model_folder.lower().replace('-', '_')}.yaml",
                            "size_bytes": item.get("size", 0),
                            "inference_speed": "Variable",
                            "description": f"Dynamically detected model {model_folder} from Hugging Face repository.",
                        }

        # Update local status for all catalog models
        self.models = {}
        for model_id, meta in catalog.items():
            local_weight_path = self.cache_dir / meta["weight_path"]
            local_config_path = self.cache_dir / meta["config_path"]
            
            is_downloaded = local_weight_path.exists() and local_weight_path.stat().st_size > 0
            file_size = local_weight_path.stat().st_size if is_downloaded else meta["size_bytes"]
            
            self.models[model_id] = {
                **meta,
                "local_weight_path": str(local_weight_path),
                "local_config_path": str(local_config_path),
                "downloaded": is_downloaded,
                "download_status": "Ready" if is_downloaded else "Not Downloaded",
                "size_mb": round(file_size / (1024 * 1024), 2),
            }

        # Set default active model
        if not self.active_model_id or self.active_model_id not in self.models:
            # Pick first downloaded or YOLOv11-S
            downloaded = [m_id for m_id, m_data in self.models.items() if m_data["downloaded"]]
            if downloaded:
                self.active_model_id = downloaded[0]
            else:
                self.active_model_id = "YOLOv11-S"

        return list(self.models.values())

    def _fetch_hf_repo_tree(self) -> List[Dict[str, Any]]:
        """Helper to fetch tree file list from HF REST API."""
        url = f"https://huggingface.co/api/models/{self.REPO_ID}/tree/main?recursive=true"
        req = urllib.request.Request(url, headers={'User-Agent': 'TrafficVisionAI/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as e:
            app_logger.warning(f"Could not reach HF API for dynamic tree scan ({e}). Using catalog.")
            return []


    def get_model_info(self, model_id: str) -> Optional[Dict[str, Any]]:
        return self.models.get(model_id)

    def get_active_model_info(self) -> Optional[Dict[str, Any]]:
        return self.models.get(self.active_model_id)

    def set_active_model(self, model_id: str) -> bool:
        if model_id in self.models:
            self.active_model_id = model_id
            app_logger.info(f"Active model switched to {model_id}")
            return True
        return False

    def download_model(self, model_id: str, progress_callback=None) -> bool:
        """
        Downloads checkpoint file and config file for specified model_id.
        """
        meta = self.models.get(model_id)
        if not meta:
            app_logger.error(f"Model ID {model_id} not found in catalog")
            return False

        weight_rel = meta["weight_path"]
        config_rel = meta["config_path"]
        
        weight_url = f"{self.BASE_HF_URL}/resolve/main/{weight_rel}"
        config_url = f"{self.BASE_HF_URL}/resolve/main/{config_rel}"
        
        dest_weight = Path(meta["local_weight_path"])
        dest_config = Path(meta["local_config_path"])
        
        dest_weight.parent.mkdir(parents=True, exist_ok=True)
        dest_config.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Download config file
            app_logger.info(f"Downloading config for {model_id} from {config_url}")
            urllib.request.urlretrieve(config_url, str(dest_config))
            
            # Download weight file with progress
            app_logger.info(f"Downloading weights for {model_id} from {weight_url}")
            
            def report(count, block_size, total_size):
                if progress_callback and total_size > 0:
                    percent = min(100.0, (count * block_size / total_size) * 100)
                    progress_callback(percent)

            urllib.request.urlretrieve(weight_url, str(dest_weight), reporthook=report)
            
            meta["downloaded"] = True
            meta["download_status"] = "Ready"
            app_logger.info(f"Successfully downloaded model {model_id}")
            return True
        except Exception as e:
            app_logger.error(f"Failed to download model {model_id}: {e}")
            meta["download_status"] = f"Error: {e}"
            return False

    def delete_model(self, model_id: str) -> bool:
        """Deletes local weight file for model_id."""
        meta = self.models.get(model_id)
        if not meta:
            return False
            
        weight_path = Path(meta["local_weight_path"])
        if weight_path.exists():
            try:
                os.remove(weight_path)
                meta["downloaded"] = False
                meta["download_status"] = "Not Downloaded"
                app_logger.info(f"Deleted local weight for model {model_id}")
                return True
            except Exception as e:
                app_logger.error(f"Error deleting weight for {model_id}: {e}")
                return False
        return True

    def verify_model(self, model_id: str) -> Tuple[bool, str]:
        """
        Verifies local weight file existence and non-zero size.
        """
        meta = self.models.get(model_id)
        if not meta:
            return False, "Model ID invalid"
            
        weight_path = Path(meta["local_weight_path"])
        if not weight_path.exists():
            return False, "Weight file missing"
            
        actual_size = weight_path.stat().st_size
        if actual_size == 0:
            return False, "Weight file is empty (0 bytes)"
            
        return True, "Checkpoint intact and verified"
