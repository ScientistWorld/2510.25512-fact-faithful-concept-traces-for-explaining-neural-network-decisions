#!/bin/bash
# Job entrypoint (hardening batch): reference + baseline from the final code,
# gym scores, better/weaker/closed-form/shortcut variants through the hidden test.
set -euo pipefail
cd /home/user
bash redteam/hardened/lib/run_hardening.sh
