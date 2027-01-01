#!/usr/bin/env bash
# Start work on one issue in its own worktree and branch.
# Usage: scripts/new_task.sh 433        -> branch task/433
#        scripts/new_task.sh P4 433     -> branch mod/p4/433 (commits get the optional [P4] area tag)
# Any branch may edit any folder (#450); the area only labels the work.
set -euo pipefail

if [[ $# -ge 2 ]]; then
  m=$(echo "$1" | tr '[:upper:]' '[:lower:]')
  issue="$2"
  branch="mod/${m}/${issue}"
  name="${m}-${issue}"
else
  issue="${1:?issue number}"
  branch="task/${issue}"
  name="task-${issue}"
fi
repo_root=$(git rev-parse --show-toplevel)
dir="$(dirname "$repo_root")/narcopolo-${name}"

git -C "$repo_root" fetch origin integration
git -C "$repo_root" worktree add "$dir" --no-track -b "$branch" origin/integration

cat <<EOF

Worktree ready: $dir  (branch $branch)

Start your agent with:
  cd "$dir" && claude

When finished and merged:
  git worktree remove "$dir"
EOF
