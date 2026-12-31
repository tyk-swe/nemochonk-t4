#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Report the latest engine timings without submitting another request."""
import argparse
import re
from collections import deque
from pathlib import Path

from configure import RUN

ROW = re.compile(r"nemochonk serve: prompt (\d+) tokens \((\d+) reused\) in ([\d.]+) ms, "
                 r"[\d.]+ tok/s; decode (\d+) tokens in ([\d.]+) ms, [\d.]+ tok/s; (stop|length)")
DRAFTS = re.compile(r"drafts (\d+) of (\d+) kept")
READING = re.compile(r"reading the prompt: ([\d,]+) of ([\d,]+) tokens, (\d+) s so far")
GENERATING = re.compile(r"\[maya\] .*?: ([\d,]+) of max [\d,]+ tokens, ([\d.]+) tok/s")


def cpu_pressure(path=Path('/proc/pressure/cpu')):
    """Host-wide Linux PSI. This is independent of the request history."""
    try:
        match = re.search(r'^some avg10=([0-9.]+)', path.read_text(), re.MULTILINE)
    except OSError:
        return
    if match:
        print(f"Host CPU pressure over the last 10 seconds: {match[1]}%")


def report(lines, count):
    rows = deque(maxlen=count)
    current = None
    for line in lines:
        if 'startup: READY at' in line:
            rows.clear()
            current = None
        elif m := READING.search(line):
            read, total, seconds = (int(x.replace(',', '')) for x in m.groups())
            current = f"Reading {read:,} of {total:,} prompt tokens in {seconds} s"
        elif m := GENERATING.search(line):
            current = f"Generating at {m[2]} tokens/s after {m[1]} tokens"
        elif '[maya] done:' in line or 'stopping (SIGTERM)' in line:
            current = None
        elif m := ROW.search(line):
            current = None
            draft = DRAFTS.search(line)
            accepted = f"{draft[1]}/{draft[2]}" if draft else "-"
            rows.append((int(m[1]), int(m[2]), float(m[3]), int(m[4]), float(m[5]), accepted))

    if current:
        print(current)
    if not rows:
        print("No completed generation timings yet.")
        return
    print("\nLast completed requests, oldest first")
    print("   Prompt     Reused  Prefill ms    Output  Decode t/s   Drafts kept")
    for prompt, reused, ms, tokens, elapsed, accepted in rows:
        rate = f"{1000 * tokens / elapsed:.2f}" if elapsed and tokens > 1 else "-"
        print(f"{prompt:9,} {reused:10,} {ms:11,.1f} {tokens:9,} {rate:>11} {accepted:>13}")
    measurable = [row for row in rows if row[3] > 1 and row[4] > 0]
    if measurable:
        total = sum(row[3] for row in measurable)
        duration = sum(row[4] for row in measurable) / 1000
        print(f"\n{total:,} tokens in {duration:.2f} s of generation, {total/duration:.2f} tokens/s")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--last', type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.last <= 1000:
        parser.error('--last must be from 1 to 1000')
    cpu_pressure()
    with (RUN / 'engine.log').open(errors='replace') as log:
        report(log, args.last)
