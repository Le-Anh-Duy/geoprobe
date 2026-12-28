#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ ! -x backend/.venv/bin/python ]; then
  echo "The demo is not installed yet. Run:  python3 demo.py setup"
  exit 1
fi
exec backend/.venv/bin/python demo.py
