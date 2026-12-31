#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Compare GPU selection records and greedy output IDs with offload held fixed.

Run on an idle T4 with the HTTP service stopped. This uses the real Maya-S
weights and exercises Q8 sparse selection, the CPU packs and MTP verification.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from configure import EXE, ROOT, TOKENIZER, configuration

sys.path.insert(0, str(ROOT / 'tools'))
from strata_tokenizer import Tokenizer  # noqa: E402


def measure(work, cfg, fast, ids, all_windows):
    file = work / f'selection-{fast}.txt'
    env = {**os.environ, **cfg['env']}
    env.update(MAYA_NC_GRAPH='0', MAYA_NC_PREFILL_STAGE='0', MAYA_NC_DRAFT_POLICY='0',
               MAYA_NC_IQ_FIXED=str(fast), MAYA_NC_IQ_PREFILL_PACK=str(fast),
               MAYA_NC_Q8_T4=str(fast),
               MAYA_NC_IDX_SEL_DUMP=str(file), MAYA_NC_IDX_FAST=str(fast),
               MAYA_NC_IDX_T4=str(fast), MAYA_NC_IDX_VERIFY=str(fast),
               MAYA_NC_SLOT_KEEP='0', MAYA_NC_PROFILE_READONLY='1')
    args = list(cfg['args'])
    args[args.index('--prompt-cache') + 1] = '4' if all_windows else '0'
    settings = ['96 temperature=0 spec=3 spec_min_p=0.4 suffix_draft=0']
    if all_windows:
        settings += [f'24 temperature=0 spec={k} spec_n_min={k-1} spec_min_p=0 suffix_draft=0'
                     for k in range(1, 9)]
    result = []
    with subprocess.Popen([str(EXE), *args], cwd=ROOT, env=env, text=True, bufsize=1,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        for line in p.stdout:
            if line.startswith('READY '):
                break
        else:
            raise RuntimeError('The engine did not start')
        try:
            prompt = ','.join(map(str, ids))
            for options in settings:
                print(f'GEN {options} {prompt}', file=p.stdin, flush=True)
                output = []
                for line in p.stdout:
                    if line.startswith('ERR '):
                        raise RuntimeError(line.strip())
                    if line.startswith('T '):
                        output.append(int(line.split()[1]))
                    if line.startswith('DONE '):
                        break
                else:
                    raise RuntimeError('No generation result')
                if len(output) < 2:
                    raise RuntimeError(f'No usable output for {options}')
                result.append(output)
        finally:
            if p.poll() is None:
                print('QUIT', file=p.stdin, flush=True)
        p.wait()
        if p.returncode:
            raise RuntimeError(f'Engine returned {p.returncode}')
    return result, file.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length', type=int, default=16949, choices=range(4096, 65537),
                        metavar='4096..65536', help='input length in tokens')
    parser.add_argument('--all-windows', action='store_true',
                        help='also request fixed speculative windows from one to eight rows')
    parser.add_argument('--force-recovery', action='store_true',
                        help='test the recovery pool even when the host is quiet')
    args = parser.parse_args()
    length = args.length
    tok = Tokenizer.from_dir(TOKENIZER)
    source = (ROOT / 'src/nemochonk/gpu/nc_gpu_backend.cu').read_text()
    start = tok.encode('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]',
                       parse_special=True)
    end = tok.encode('\nExplain the code and its memory layout in detail.') + [tok.special_tokens['[/INST]']]
    ids = start + tok.encode(source[:length * 8])[:length - len(start) - len(end)] + end
    assert len(ids) == length
    cfg = configuration()
    if args.force_recovery:
        # The reference has no prepared weight cache and therefore always
        # uses the original worker pool.
        cfg['env']['MAYA_NC_CPU_RECOVERY'] = '24'
    with tempfile.TemporaryDirectory() as tmp:
        ref, selections = measure(Path(tmp), cfg, 0, ids, args.all_windows)
        opt, optimized = measure(Path(tmp), cfg, 1, ids, args.all_windows)
    assert ref == opt, 'Output tokens differ'
    assert selections and b'#' not in selections and selections == optimized, 'Sparse index records differ'
    print(f'PASS. Matched {sum(map(len, ref))} output tokens and {len(selections.splitlines())} selection records.')


if __name__ == '__main__':
    main()
