#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Copy the AIM344 support-case cards into each skill's references/ folder.

Usage: sync-case-cards.py <workshop>/static/aim344-case-cards.md [--xid-log <workshop>/static/aim344-xid-incident-log.md]

The workshop's case-card file is the source. Each card (a `###` section) goes
to the skill listed in CARDS, under its `## Incident` heading. A card that
matches no entry, or an entry that matches no card, is an error, so a renamed
or new card cannot be dropped silently. The copies get markdownlint fixes
only: a language on bare code fences, unique "Answer" headings and single
blank lines. The text is otherwise unchanged.
"""
import argparse
from pathlib import Path
import re
import shutil
import sys

SKILLS = Path(__file__).resolve().parent.parent
# Phrase in the card's ### title -> skill that carries it.
CARDS = {
    'A benchmark that ran slower': 'gpu-nccl-efa-baseline',
    'Local disk writes fail': 'gpu-collective-timeout',
    'running for 19.8 hours': 'gpu-collective-timeout',
    'Every worker aborts with an EFA error': 'gpu-collective-timeout',
    'Card B:': 'gpu-collective-timeout',
    'NaN on one node': 'gpu-replica-hash-check',
    'Card C:': 'gpu-xid-recovery',
    'Card A:': 'gpu-xid-recovery',
    'crash-loops on a closed connection': 'gpu-stop-cost',
}
TITLES = {
    'gpu-nccl-efa-baseline': 'Case cards: slow collectives',
    'gpu-collective-timeout': 'Case cards: timeouts, hangs and the earliest error',
    'gpu-replica-hash-check': 'Case cards: wrong results with passing checks',
    'gpu-xid-recovery': 'Case cards: Xid errors and missing GPUs',
    'gpu-stop-cost': 'Case card: a crash loop and what it cost',
}
NOTE = ('> Production support-case cards from the AWS re:Invent 2026 AIM344 workshop. '
        'Times are relative to the first line of each excerpt unless noted. '
        'Try the questions before reading the answer.')


def split_cards(text):
    """Yield (incident heading, card title, card lines) for every ### card."""
    incident, card, lines = None, None, []
    in_fence = False
    for line in text.splitlines():
        if line.startswith('```'):
            in_fence = not in_fence
        if not in_fence and (line.startswith('## ') or line.startswith('### ')):
            if card:
                yield incident, card, lines
            card, lines = None, []
            if line.startswith('## '):
                incident = line[3:].strip()
                continue
            card = line[4:].strip()
        if card:
            lines.append(line)
    if card:
        yield incident, card, lines


def lint(lines, title):
    out, in_fence = [], False
    for line in lines:
        if line.startswith('```'):
            if not in_fence and line.strip() == '```':
                line = '```text'
            in_fence = not in_fence
        elif not in_fence and line.strip() == '#### Answer':
            line = f'#### Answer: {title}'
        if not in_fence and line.startswith('#') and out and out[-1].strip():
            out.append('')
        if not in_fence and out and out[-1].startswith('#') and not out[-1].startswith('# ') and line.strip():
            out.append('')
        out.append(line)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cards', type=Path)
    parser.add_argument('--xid-log', type=Path)
    args = parser.parse_args()

    per_skill, used = {}, set()
    for incident, title, lines in split_cards(args.cards.read_text()):
        keys = [k for k in CARDS if k in title]
        if len(keys) != 1:
            sys.exit(f'card "{title}" matches {len(keys)} entries of CARDS; update the mapping')
        used.add(keys[0])
        per_skill.setdefault(CARDS[keys[0]], []).append((incident, title, lines))
    if unused := set(CARDS) - used:
        sys.exit(f'no card matches {sorted(unused)}; was a card renamed or removed?')

    for skill, cards in per_skill.items():
        body, last_incident = [f'# {TITLES[skill]}', '', NOTE, ''], None
        for incident, title, lines in cards:
            if incident != last_incident:
                body += [f'## {incident}', '']
                last_incident = incident
            body += lint(lines, title) + ['']
        text = re.sub(r'\n{3,}', '\n\n', '\n'.join(body)).rstrip() + '\n'
        target = SKILLS / skill / 'references/case-cards.md'
        changed = not target.exists() or target.read_text() != text
        target.write_text(text)
        print(f'{"updated" if changed else "same   "} {target.relative_to(SKILLS)} ({len(cards)} card(s))')

    if args.xid_log:
        target = SKILLS / 'gpu-xid-recovery/references/incident5-recorded-log.md'
        changed = target.read_text() != args.xid_log.read_text()
        shutil.copyfile(args.xid_log, target)
        print(f'{"updated" if changed else "same   "} {target.relative_to(SKILLS)}')


if __name__ == '__main__':
    main()
