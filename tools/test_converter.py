"""CPU checks for the converter, with optional checkpoint-backed validation."""

import argparse
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import gguf
import numpy as np

import nemochonk as nc

ROOT = Path(__file__).resolve().parents[1]
BASE = None


class ConverterTest(unittest.TestCase):
    def test_exact_target_set(self):
        rows = list(nc.targets())
        self.assertEqual(len({n for _, n, _ in rows}), 72)
        self.assertEqual(Counter(n.split('.')[2] for _, n, _ in rows),
                         {'attn_output': 28, 'ffn_down_shexp': 22, 'ffn_latent_up': 22})
        self.assertEqual({i for i, _, _ in rows}, set(range(8, 36)))

    def test_per_direction_scales(self):
        rng = np.random.default_rng(42)
        w = rng.normal(size=(30, 50))
        u, _ = np.linalg.qr(rng.normal(size=(30, 3)))
        s = np.array([.5, 1., 1.15])
        x = rng.normal(size=50)
        y = w @ x
        a, b = nc.factors(w, u, s, np.float32)
        for scale in (0., .5, 1.):
            expected = y - scale * sum(k * v * np.dot(v, y) for k, v in zip(s, u.T))
            np.testing.assert_allclose(y + scale * b @ (a @ x), expected, atol=1e-6)

    def test_bad_edit(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'wrong.safetensors'
            path.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'edit checksum'):
                nc.read_edit(path, fetch=True)
            self.assertEqual(path.read_bytes(), b'wrong')

    def test_missing_shard(self):
        with self.assertRaisesRegex(ValueError, '2 model files'):
            nc.model([Path('unused')], nc.BASE_SHA)

    def test_wrong_base(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'wrong.gguf'
            path.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'model checksum'):
                nc.model([path], [nc.BASE_SHA[0]])

    def test_saved_files(self):
        import json
        if BASE is None:
            self.skipTest('specify --base after creating the adapter and probes')
        report = json.loads((ROOT / 'docs/conversion.json').read_text())
        with np.load(ROOT / 'adapters/probes.npz', allow_pickle=False) as probes:
            error = nc.verify(ROOT / 'adapters/NemoChonk-Uncensored.gguf',
                              report['gufo_base_identity'], probes, np.float32)
        self.assertLess(error, 2e-6)
        self.assertEqual(len(report['projected_distance_ratio']), 72)
        self.assertLess(max(report['projected_distance_ratio'].values()), .05)

    def test_independent_q8(self):
        if BASE is None:
            self.skipTest('specify --base for direct Q8_0 checks')
        tensors = {t.name: t for shard in sorted(BASE.glob('*.gguf'))
                   for t in gguf.GGUFReader(shard).tensors}
        edit = nc.read_edit(ROOT / 'assets/openuncensored' / nc.EDIT_FILE, False)
        raw_type = np.dtype([('scale', '<f2'), ('q', 'i1', 32)])
        # No gguf.dequantize or computed LoRA factors in this reference.
        with np.load(ROOT / 'adapters/probes.npz', allow_pickle=False) as probes:
            for i, name, inputs in nc.targets():
                raw = tensors[name].data.reshape(-1).view(raw_type)
                self.assertEqual(len(raw), 3072 * inputs // 32)
                x = probes[name + '.x'].reshape(8, -1, 32).astype(np.float64)
                q = raw['q'].reshape(3072, -1, 32)
                scale = raw['scale'].reshape(3072, -1).astype(np.float64)
                y = np.einsum('pbk,obk,ob->po', x, q, scale, optimize=False)
                np.testing.assert_allclose(y, probes[name + '.y'], rtol=1e-6, atol=1e-7)
                u = edit[f'B.{i}'].astype(np.float64)
                delta = -sum(np.outer(y @ col, col) * k for col, k in zip(u.T, edit[f's.{i}']))
                np.testing.assert_allclose(delta, probes[name + '.delta'], rtol=1e-6, atol=1e-7)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path)
    BASE = p.parse_args().base
    unittest.main(argv=['test_converter'], verbosity=2)
