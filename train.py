# train.py
"""
Breast Cancer Detection - Root training wrapper.
This script redirects to scripts/train.py to maintain consistency
with the repository structure while providing a convenient entry point.
"""

import sys
import subprocess
import os

def main():
    # Path to the actual training script
    script_path = os.path.join("scripts", "train.py")
    
    # Check if we are running from a venv
    # On Windows, we prefer the venv path explicitly if present in the parent dir
    venv_python = os.path.join("..", ".venv", "Scripts", "python.exe")
    if not os.path.exists(venv_python):
        venv_python = sys.executable  # Fallback to current python
    
    # Pass all arguments to the underlying script
    cmd = [venv_python, script_path] + sys.argv[1:]
    
    print(f"Executing: {' '.join(cmd)}")
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
