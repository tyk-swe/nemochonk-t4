#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Verify the pinned Maya-S model and extract its tokenizer for the T4 launcher."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from configure import MODEL, ROOT, TOKENIZER

NOTICE = 'Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya'


def model_spec():
    manifest = json.loads((ROOT / 'tools/nemochonk/download.json').read_text())
    quant = manifest['quants'][manifest['name'] + '-Maya-S']
    size, digest = quant['files'][MODEL.name]
    url = (f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/"
           f"{quant['folder']}/{MODEL.name}")
    return url, size, digest


def verify(path, size, digest):
    actual = path.stat().st_size
    if actual != size:
        raise SystemExit(f'{path} has {actual:,} bytes. Expected {size:,}.')
    print(f'Checking SHA-256 for {path.name} ({size:,} bytes)…', flush=True)
    with path.open('rb') as source:
        checksum = hashlib.file_digest(source, 'sha256').hexdigest()
    if checksum != digest:
        raise SystemExit(f'Checksum mismatch for {path}. Inspect the file before retrying.')


def prepare(download):
    url, size, digest = model_spec()
    if not MODEL.is_file():
        if MODEL.is_symlink() or MODEL.exists():
            raise SystemExit(f'Expected a regular GGUF at {MODEL}.')
        if not download:
            raise SystemExit(f'Place the GGUF at {MODEL} or use --download to fetch it.')
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        part = MODEL.with_suffix('.gguf.part')
        if part.is_symlink():
            raise SystemExit(f'Cannot resume a symlink at {part}.')
        if not part.exists() or part.stat().st_size < size:
            subprocess.run(['curl', '--fail', '--location', '--retry', '4', '--continue-at', '-',
                            '--proto', '=https', '--output', str(part), url], check=True)
        verify(part, size, digest)
        # Publish the verified file without replacing a concurrent download.
        os.link(part, MODEL)
        part.unlink()
    else:
        verify(MODEL, size, digest)

    with tempfile.TemporaryDirectory(dir=MODEL.parent) as directory:
        extracted = Path(directory) / 'tokenizer'
        subprocess.run([sys.executable, str(ROOT / 'tools/nemochonk_extract_tokenizer.py'),
                        str(MODEL), str(extracted)], check=True)
        if TOKENIZER.exists():
            for new in extracted.iterdir():
                current = TOKENIZER / new.name
                if not current.is_file() or current.read_bytes() != new.read_bytes():
                    raise SystemExit(f'{current} is missing or differs. Move the old tokenizer aside and rerun.')
        else:
            extracted.rename(TOKENIZER)
    print(f'Maya-S and tokenizer verified in {MODEL.parent}')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, epilog=NOTICE)
    parser.add_argument('--download', action='store_true', help='fetch the 38.6 GB GGUF if missing, resuming a partial download')
    args = parser.parse_args()
    print(NOTICE, flush=True)
    prepare(args.download)
