import sys
import os
import site
import subprocess
import urllib.request

user_site = os.path.expanduser(r"~\AppData\Roaming\Python\Python310\site-packages")
if os.path.exists(user_site):
    site.addsitedir(user_site)

def check_and_install_dependencies():
    print("Checking TrafficVision AI Python dependencies...")
    try:
        import PySide6
        import torch
        import cv2
        import ultralytics
        import reportlab
        print("[OK] All required core packages are installed and verified.")
    except ImportError as e:
        print(f"Installing missing package: {e}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "-r", "requirements.txt"])

def ensure_class_file():
    classes_file = "uvh_classes.txt"
    if not os.path.exists(classes_file):
        print(f"Downloading base {classes_file} from HF repo...")
        url = "https://huggingface.co/iisc-aim/UVH-26/raw/main/uvh_classes.txt"
        try:
            urllib.request.urlretrieve(url, classes_file)
            print(f"[OK] Downloaded {classes_file}")
        except Exception as e:
            print(f"Warning: Could not download {classes_file}: {e}")

if __name__ == "__main__":
    check_and_install_dependencies()
    ensure_class_file()
