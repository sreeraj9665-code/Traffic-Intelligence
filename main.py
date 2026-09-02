#!/usr/bin/env python3
"""
TrafficVision AI - Intelligent Indian Traffic Analysis Desktop Application
Entry Point Script
"""

import sys
import os

user_site = os.path.expanduser(r"~\AppData\Roaming\Python\Python310\site-packages")
if os.path.exists(user_site) and user_site not in sys.path:
    sys.path.insert(0, user_site)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from bootstrap import check_and_install_dependencies, ensure_class_file
from src.app import run_app

def main():
    print("=" * 60)
    print("        TrafficVision AI Desktop Application")
    print("   Powered by UVH-26 Model Suite (iisc-aim/UVH-26)")
    print("=" * 60)
    
    ensure_class_file()
    run_app()

if __name__ == "__main__":
    main()
