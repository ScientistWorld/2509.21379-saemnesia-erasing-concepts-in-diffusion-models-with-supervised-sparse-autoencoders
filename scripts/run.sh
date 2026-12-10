#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team check. Restored with git afterwards.
set -euo pipefail
cd /home/user
bash /home/user/redteam/run_all.sh
