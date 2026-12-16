#!/usr/bin/env bash
# D-ConToUR — macOS / Linux launcher
# Double-click (if executable) or run:  bash launch_app.sh

set -e
cd "$(dirname "$0")"

echo "Installing / updating dependencies …"
python3 -m pip install -q -r requirements.txt

echo "Starting D-ConToUR …"
python3 -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
