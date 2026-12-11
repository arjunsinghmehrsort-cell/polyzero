#!/usr/bin/env bash
# Double-click target (via "Push PolyZero to GitHub.desktop"): push local main with the wizard.
cd "$(dirname "$0")/.." || exit 1
PUSH_BRANCH=main ./scripts/push_to_github.sh
echo
read -rp "Press Enter to close this window " _
