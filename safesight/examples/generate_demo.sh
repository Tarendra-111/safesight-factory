#!/usr/bin/env sh
# One command: generate -> validate -> evaluate (honest baselines + simulated stand-ins) -> report
set -e
python -m safesight demo --config configs/demo.yaml --output artifacts/demo
echo "Open artifacts/demo/report.html  |  dashboard: python -m safesight dashboard --input artifacts/demo"
