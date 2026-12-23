#!/bin/bash
# Dobbeltklik for at starte Vindmølle Designer.
cd "$(dirname "$0")" || exit 1
# Kald venv'ens Python direkte: "activate" husker den gamle sti, hvis mappen flyttes.
for py in ../venv/bin/python3 venv/bin/python3; do
  if "$py" -c "import numpy, scipy" 2>/dev/null; then exec "$py" server.py; fi
done
echo "Første gang: henter numpy og scipy. Det tager et par minutter."
python3 -m venv venv && venv/bin/python3 -m pip install -r requirements.txt && exec venv/bin/python3 server.py
echo "Det lykkedes ikke. Installer Python 3 fra python.org, og prøv igen."
