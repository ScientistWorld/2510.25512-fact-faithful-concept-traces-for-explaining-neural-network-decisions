#!/bin/bash
# TEMPORARY (redteam iteration): run the redteam batch. Restored via git at the end.
set -euo pipefail
cd /home/user
bash redteam/lib/run_all.sh
