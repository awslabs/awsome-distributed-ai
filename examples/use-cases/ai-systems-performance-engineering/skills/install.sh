#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Install the gpu-* agent skills of this folder into any agent's skills directory.
#
#   ./install.sh [--dest DIR ...] [--agent claude|opencode|kiro|all] [--scope global|project]
#                [--project-dir DIR] [--link] [--force] [--uninstall]
#
# --dest DIR installs into DIR, for any agent that reads the SKILL.md format; repeat it for
# several. --agent names are shortcuts for the directories of the agents the skills were tested
# with, at --scope global (default) or project. Without --dest or --agent: --agent all.
# --link symlinks instead of copying, so a `git pull` updates the installed skills. An existing
# skill of the same name is left alone unless --force is given; after a `git pull`, run again
# with --force to update copies. --uninstall removes a skill only if it is a symlink into this
# folder or a copy identical to it; anything else is kept unless --force is given.
set -euo pipefail

AGENT='' SCOPE=global PROJECT_DIR=$PWD LINK=0 FORCE=0 UNINSTALL=0
DESTS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest|--agent|--scope|--project-dir)
      if [[ $# -lt 2 || $2 == -* ]]; then echo "$1 needs a value" >&2; exit 2; fi ;;
  esac
  case "$1" in
    --dest) DESTS+=("$2"); shift 2 ;;
    --agent) AGENT=$2; shift 2 ;;
    --scope) SCOPE=$2; shift 2 ;;
    --project-dir) PROJECT_DIR=$2; shift 2 ;;
    --link) LINK=1; shift ;;
    --force) FORCE=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) sed -n '5,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

agent_dir() {
  case "$1:$SCOPE" in
    claude:global)    echo "$HOME/.claude/skills" ;;
    claude:project)   echo "$PROJECT_DIR/.claude/skills" ;;
    opencode:global)  echo "${XDG_CONFIG_HOME:-$HOME/.config}/opencode/skills" ;;
    opencode:project) echo "$PROJECT_DIR/.opencode/skills" ;;
    kiro:global)      echo "$HOME/.kiro/skills" ;;
    kiro:project)     echo "$PROJECT_DIR/.kiro/skills" ;;
    *) echo "invalid --agent/--scope: $1/$SCOPE" >&2; exit 2 ;;
  esac
}

if [[ -z $AGENT && ${#DESTS[@]} -eq 0 ]]; then AGENT=all; fi
case "$AGENT" in
  '') ;;
  all) for a in claude opencode kiro; do DESTS+=("$(agent_dir "$a")"); done ;;
  claude|opencode|kiro) DESTS+=("$(agent_dir "$AGENT")") ;;
  *) echo "invalid --agent: $AGENT" >&2; exit 2 ;;
esac

# True if $1 is this folder's skill $2: a symlink to it, or a copy identical to it.
ours() {
  local target=$1 skill=$2
  if [[ -L $target ]]; then
    [[ "$(cd "$target" 2>/dev/null && pwd -P)" == "$(cd "$skill" && pwd -P)" ]]
  else
    diff -rq "$skill" "$target" >/dev/null 2>&1
  fi
}

# Physical path of $1, which need not exist yet: resolve its nearest existing ancestor.
physical() {
  local path=$1 rest=''
  [[ $path == /* ]] || path="$PWD/$path"
  while [[ ! -d $path ]]; do
    rest="/$(basename "$path")$rest"
    path=$(dirname "$path")
  done
  echo "$(cd "$path" && pwd -P)$rest"
}

# A destination that is this folder, or inside it, would delete or nest the source skills.
SRC_PHYS=$(cd "$SRC" && pwd -P)
for dest in "${DESTS[@]}"; do
  dest_phys=$(physical "$dest")
  if [[ $dest_phys == "$SRC_PHYS" || $dest_phys == "$SRC_PHYS"/* ]]; then
    echo "refusing to use this skills folder, or a folder inside it, as a destination: $dest" >&2
    exit 2
  fi
done

for dest in "${DESTS[@]}"; do
  if [[ $UNINSTALL -eq 1 ]]; then
    for skill in "$SRC"/gpu-*/; do
      skill=${skill%/}
      name=$(basename "$skill")
      target="$dest/$name"
      [[ -e $target || -L $target ]] || continue
      if ours "$target" "$skill" || [[ $FORCE -eq 1 ]]; then
        rm -rf "${dest:?}/$name"
        echo "removed $target"
      else
        echo "skip    $target (differs from this folder; use --force to remove)"
      fi
    done
    continue
  fi
  mkdir -p "$dest"
  for skill in "$SRC"/gpu-*/; do
    skill=${skill%/}
    name=$(basename "$skill")
    target="$dest/$name"
    if [[ -e $target || -L $target ]]; then
      if [[ $FORCE -eq 0 ]]; then
        echo "skip    $target (exists; use --force to replace)"
        continue
      fi
      rm -rf "${dest:?}/$name"
    fi
    if [[ $LINK -eq 1 ]]; then
      ln -s "$skill" "$target"
    else
      cp -R "$skill" "$target"
    fi
    echo "added   $target"
  done
done
