#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Local, single-user OMP configuration for Project Maya on this T4 host."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT.parent
MODEL = HOME / 'models/NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf'
TOKENIZER = HOME / 'models/tokenizer'
EXE = ROOT / 'build-sm75/maya-nemochonk'
RUN = HOME / 'run'
PROFILES = Path(__file__).resolve().parent / 'profiles'


def profile_file(name):
    local = MODEL.parent / name
    return local if local.is_file() else PROFILES / name


def configuration():
    env = {
        'MAYA_NC_CPU_LANE_CPUS': ','.join(str(i) for i in range(0, 32, 2)),
        'MAYA_NC_CPU_FLOW': '2',
        'MAYA_NC_CPU_RECOVERY': 'auto',
        'MAYA_NC_IQ_CPU_TIER': 'avx512bw',
        'MAYA_NC_IQ_FIXED': '1',
        'MAYA_NC_IQ_PREFILL_PACK': '1',
        'MAYA_NC_PREFILL_EARLY_MOE': '1',
        'MAYA_NC_IDX_FAST': '1',
        'MAYA_NC_IDX_T4': '1',
        'MAYA_NC_Q8_T4': '1',
        'MAYA_NC_IDX_VERIFY': '1',
        'MAYA_NC_DIRECT_IO': '0',
        'MAYA_NC_LOOKUP_JSON': '2',
        'MAYA_NC_MTP_DRAFT_VOCAB': '16384',
        'MAYA_NC_MTP_DRAFT_VOCAB_DYN': '2048',
        'MAYA_NC_MTP_DRAFT_VOCAB_FILE': str(ROOT / 'data/draft-vocab-nemochonk.bin'),
        'MAYA_NC_EXP_PROMOTE': '0',
        'MAYA_NC_BATCH_MAX': '4096',
        'MAYA_Q4_SNAPSHOT_EVERY': '4096',
        'MAYA_Q4_SNAPSHOT_WRITTEN': '512',
        'MAYA_NC_SNAPSHOT_TAIL': '64',
        'MAYA_NC_SLOT_KEEP': '1',
        'MAYA_NC_SLOT_FILE': 'off',
        'MAYA_NC_SLOT_CAP': '3',
        'MAYA_NC_SLOT_MIN': '2048',
        'MAYA_NC_SLOT_MIB': '12288',
    }
    profile = profile_file('omp.eprof')
    if profile.is_file():
        env.update(MAYA_NC_PROFILE=str(profile), MAYA_NC_PROFILE_READONLY='1')
    vocab = profile_file('omp-draft.bin')
    if vocab.is_file() and vocab.stat().st_size == 12288 * 4:
        env.update(MAYA_NC_MTP_DRAFT_VOCAB='12288', MAYA_NC_MTP_DRAFT_VOCAB_FILE=str(vocab))
    return dict(
        exe=str(EXE), cwd=str(ROOT), backend='cuda', gpu=[0], env=env,
        args=['--serve', '--backend', 'cuda', '--model', str(MODEL),
              '--max-context', '409600', '--kv', 'q8', '--drafting', 'mtp+lookup',
              '--expert-cache', '4900', '--cpu-threads', '30', '--prompt-cache', '24'],
        tokenizer=str(TOKENIZER), chat_template=str(TOKENIZER / 'chat_template.jinja'),
        model_name='mistral-maya-s', host='127.0.0.1', port=8082, fit_max_tokens=True,
        sampling=dict(temperature=0.2, top_p=0.95), reasoning_effort='low',
        log=str(RUN / 'engine.log'),
        installer=dict(family='nemochonk', quant='Maya-S', nemochonk_quant='maya-s',
                       mtp='builtin', drafting='mtp+lookup'),
    )


if __name__ == '__main__':
    os.umask(0o077)
    for f in (MODEL, EXE, TOKENIZER / 'vocab.json', TOKENIZER / 'chat_template.jinja'):
        if not f.is_file():
            raise SystemExit(f'Missing file {f}')
    RUN.mkdir(exist_ok=True)
    tmp = RUN / f'live.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(configuration(), indent=2) + '\n')
    tmp.replace(RUN / 'live.json')
