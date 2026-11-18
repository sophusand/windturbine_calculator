#!/bin/bash
# Dobbeltklik for at starte Vindmølle Designer.
cd "$(dirname "$0")"
if [ -f ../venv/bin/activate ]; then
  source ../venv/bin/activate
fi
exec python3 server.py
