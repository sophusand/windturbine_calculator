#!/bin/bash
# Double-click to start Wind Turbine Designer.
cd "$(dirname "$0")" || exit 1
# Call the venv's Python directly: "activate" remembers the old path if the folder is moved.
for py in ../venv/bin/python3 venv/bin/python3; do
  if "$py" -c "import numpy, scipy" 2>/dev/null; then exec "$py" server.py; fi
done
echo "First time: fetching numpy and scipy. It takes a couple of minutes."
python3 -m venv venv && venv/bin/python3 -m pip install -r requirements.txt && exec venv/bin/python3 server.py
echo "That did not work. Install Python 3 from python.org and try again."
