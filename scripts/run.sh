#!/bin/bash
# Job entrypoint: reproduce the reference end to end from the downloaded artifacts
# (reference concept layers + channel baseline -> train and hidden-test scores).
# The hardening check that rescored every variant and shortcut is
# redteam/hardened/lib/run_final.sh (results in redteam/hardened/final/).
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
