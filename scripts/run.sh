#!/bin/bash
# Job entrypoint (final hardening check): reference end to end from the final code
# (scripts/reproduce.sh), then every saved variant and shortcut through the hidden test
# in a sandbox, a lone reference rerun, and the analysis.
set -euo pipefail
cd /home/user
bash redteam/hardened/lib/run_final.sh
