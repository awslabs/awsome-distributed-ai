#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Install the GPU failure-diagnosis skills for Claude Code, OpenCode and/or Kiro.
#
#   ./install.sh [--agent claude|opencode|kiro|all] [--scope global|project]
#                [--project-dir DIR] [--link] [--force] [--uninstall]
#
# Defaults: --agent all --scope global. --link symlinks instead of copying, so
# a `git pull` updates the installed skills. Existing skills of the same name
# are left alone unless --force is given; after a `git pull`, run again with
# --force to update copies. --uninstall removes only the gpu-* skills of this
# folder from the chosen agents and scope.
set -euo pipefail

AGENT=all SCOPE=global PROJECT_DIR=$PWD LINK=0 FORCE=0 UNINSTALL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --agent) AGENT=$2; shift 2 ;;
    --scope) SCOPE=$2; shift 2 ;;
    --project-dir) PROJECT_DIR=$2; shift 2 ;;
    --link) LINK=1; shift ;;
    --force) FORCE=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) sed -n '5,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

target_dir() {
  case "$1:$SCOPE" in
    claude:global)   echo "$HOME/.claude/skills" ;;
    claude:project)  echo "$PROJECT_DIR/.claude/skills" ;;
    opencode:global) echo "${XDG_CONFIG_HOME:-$HOME/.config}/opencode/skills" ;;
    opencode:project) echo "$PROJECT_DIR/.opencode/skills" ;;
    kiro:global)     echo "$HOME/.kiro/skills" ;;
    kiro:project)    echo "$PROJECT_DIR/.kiro/skills" ;;
    *) echo "invalid --agent/--scope: $1/$SCOPE" >&2; exit 2 ;;
  esac
}

case "$AGENT" in
  all) AGENTS=(claude opencode kiro) ;;
  claude|opencode|kiro) AGENTS=("$AGENT") ;;
  *) echo "invalid --agent: $AGENT" >&2; exit 2 ;;
esac

for agent in "${AGENTS[@]}"; do
  dest=$(target_dir "$agent")
  if [[ $UNINSTALL -eq 1 ]]; then
    for skill in "$SRC"/gpu-*/; do
      name=$(basename "$skill")
      if [[ -e "$dest/$name" || -L "$dest/$name" ]]; then
        rm -rf "${dest:?}/$name"
        echo "removed $dest/$name"
      fi
    done
    continue
  fi
  mkdir -p "$dest"
  for skill in "$SRC"/gpu-*/; do
    name=$(basename "$skill")
    if [[ -e "$dest/$name" || -L "$dest/$name" ]]; then
      if [[ $FORCE -eq 0 ]]; then
        echo "skip   $dest/$name (exists; use --force to replace)"
        continue
      fi
      rm -rf "${dest:?}/$name"
    fi
    if [[ $LINK -eq 1 ]]; then
      ln -s "${skill%/}" "$dest/$name"
    else
      cp -R "${skill%/}" "$dest/$name"
    fi
    echo "added  $dest/$name"
  done
done
