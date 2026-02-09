#!/bin/bash
# Face Tagging Dashboard Launcher
# Activates the virtual environment and starts the Flask web UI

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
source insightface_env/bin/activate

# Start Flask server and open browser
echo "Starting Face Tagging Dashboard..."
echo "URL: http://localhost:5000/dashboard"

# Open browser after a short delay
(sleep 2 && xdg-open http://localhost:5000/dashboard 2>/dev/null) &

python tag_ui.py --host 0.0.0.0
