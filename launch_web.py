import os
import subprocess
import sys
import urllib.request
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STREAMLIT_EXE = os.path.join(BASE_DIR, ".venv", "Scripts", "streamlit.exe")
APP_PY = os.path.join(BASE_DIR, "app.py")
URL = "http://localhost:8501"


def is_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def main():
    if is_running(URL):
        print(f"LogD-Guard Workbench is already running at {URL}. Opening browser...")
        webbrowser.open(URL)
        return

    print(f"Starting LogD-Guard Workbench at {URL} ...")
    subprocess.run([STREAMLIT_EXE, "run", APP_PY, "--server.port", "8501"], cwd=BASE_DIR)


if __name__ == "__main__":
    main()
