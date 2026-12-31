#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Check the published T4 files without a GPU, model download or running service."""
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import configure  # noqa: E402
import prepare  # noqa: E402

PROFILES = HERE / 'profiles'


class ProfileTests(unittest.TestCase):
    def test_bundled_profiles(self):
        for record in (PROFILES / 'SHA256SUMS').read_text().splitlines():
            digest, filename = record.split()
            self.assertEqual(hashlib.sha256((PROFILES / filename).read_bytes()).hexdigest(), digest)
        vocab = struct.unpack('<12288I', (PROFILES / 'omp-draft.bin').read_bytes())
        self.assertEqual(len(set(vocab)), 12288)
        self.assertLess(max(vocab), 262144)
        self.assertEqual(vocab[:256], tuple(range(256)))
        profile = (PROFILES / 'omp.eprof').read_bytes()
        self.assertEqual(struct.unpack_from('<8s3I', profile), (b'NCEPROF1', 40, 512, 1))
        self.assertEqual(len(profile), 20 + 41 * 512 * 8)

    def test_profile_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / configure.MODEL.name
            with patch.object(configure, 'MODEL', model):
                env = configure.configuration()['env']
                self.assertEqual(env['MAYA_NC_PROFILE'], str(PROFILES / 'omp.eprof'))
                self.assertEqual(env['MAYA_NC_PROFILE_READONLY'], '1')
                self.assertEqual(env['MAYA_NC_MTP_DRAFT_VOCAB_FILE'], str(PROFILES / 'omp-draft.bin'))
                self.assertEqual(int(env['MAYA_NC_MTP_DRAFT_VOCAB']), 12288)
                self.assertEqual(int(env['MAYA_NC_MTP_DRAFT_VOCAB_DYN']), 2048)
                custom = Path(tmp) / 'omp.eprof'
                custom.write_bytes((PROFILES / custom.name).read_bytes())
                self.assertEqual(configure.configuration()['env']['MAYA_NC_PROFILE'], str(custom))

    def test_omp_matches_server(self):
        cfg = configure.configuration()
        provider = yaml.safe_load((HERE / 'models.yml').read_text())['providers']['maya']
        model, = provider['models']
        args = cfg['args']
        ctx = int(args[args.index('--max-context') + 1])
        self.assertEqual(ctx, 409600)
        self.assertEqual(cfg['host'], '127.0.0.1')
        self.assertEqual(provider['baseUrl'], f"http://{cfg['host']}:{cfg['port']}/v1")
        self.assertEqual(model['id'], cfg['model_name'])
        self.assertEqual(model['contextWindow'], ctx)
        self.assertTrue(cfg['fit_max_tokens'])
        self.assertEqual(args[args.index('--drafting') + 1], 'mtp+lookup')
        compaction = yaml.safe_load((HERE / 'omp.yml').read_text())['compaction']
        self.assertFalse(compaction['asyncEnabled'])
        self.assertGreater(compaction['thresholdTokens'], 400000)
        self.assertEqual(compaction['thresholdTokens'] + compaction['reserveTokens'], ctx)
        self.assertEqual(compaction['idleThresholdTokens'], compaction['thresholdTokens'])

    def test_model_manifest(self):
        url, size, digest = prepare.model_spec()
        self.assertTrue(url.endswith('/Maya-S/' + configure.MODEL.name))
        self.assertEqual(size, 38_628_042_176)
        self.assertEqual(digest, '72fc45471a23d6ff9d7304a3f76f75dcf0daf467035b008d39fb2adc474fdd86')

    def test_bad_download_never_replaces_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / 'example.gguf'
            part = model.with_suffix('.gguf.part')
            part.write_bytes(b'bad!')
            spec = ('https://example.invalid/', 4, hashlib.sha256(b'good').hexdigest())
            with patch.object(prepare, 'MODEL', model), patch.object(prepare, 'model_spec', return_value=spec):
                with patch.object(prepare.subprocess, 'run') as run:
                    with self.assertRaisesRegex(SystemExit, 'Checksum mismatch'):
                        prepare.prepare(True)
                    run.assert_not_called()
                self.assertFalse(model.exists())
                self.assertEqual(part.read_bytes(), b'bad!')


if __name__ == '__main__':
    unittest.main()
