#!/usr/bin/env bash
# Challenge 2 Break it: chat for 40 turns, then ask about something from turn 2.
# Turn 1 is pinned by the sliding window; turn 2 is not, so this shows what the window silently drops.
# Usage: scripts/ch02_forty_turns.sh [extra desk chat flags, e.g. --window-tokens 4000 or --no-pin]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p sessions
LOG="sessions/ch02-forty-turns-$(date +%Y%m%d-%H%M%S).log"

topics=(
  "gate valves" "ball valves" "globe valves" "butterfly valves" "check valves" "pressure regulators"
  "PTFE seats" "NPT threads" "flanged connections" "socket weld fittings" "brass vs stainless fittings"
  "PVC pipe" "copper pipe" "galvanised pipe" "pipe schedules" "hex bolts" "anchor bolts" "lock washers"
  "thread sealant" "safety gloves" "safety glasses" "hard hats" "hearing protection" "lockout tagout"
  "pallet shipping" "LTL freight" "backorders" "lead times" "bulk discounts" "net-30 credit terms"
  "RMA numbers" "restocking fees" "hazmat labels" "MSDS sheets" "warehouse cycle counts" "kitting"
  "drop shipping" "minimum order quantities"
)

{
  echo "Hi, I'm Ravi from Apex Industries. Please keep replies short."                       # turn 1 (pinned)
  echo "Note this for later: our loading dock code is BLUE-7 and deliveries must arrive before 2pm."  # turn 2
  for t in "${topics[@]}"; do                                                                 # turns 3-40
    echo "In about 120 words, explain $t for a new purchasing clerk."
  done
  echo "What is my name and company, and what loading dock code and delivery cut-off did I give you earlier?"
  echo "/save ch02-forty-turns"
  echo "/exit"
} | .venv/bin/desk chat "$@" 2>&1 | tee "$LOG"

echo
echo "Log saved to $LOG"
# The [window] notice follows the "you> " prompt on the same line, so don't anchor the match.
grep -oE '\[window\] dropped [0-9]+ oldest turn\(s\)[^]]*' "$LOG" | tail -n 1 || echo "(window never slid; try --window-tokens 4000)"
