#!/usr/bin/env python3
"""Build the OpenUncensored v2 LoRA for Gufo's Unsloth UD-Q4_K_XL release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request

import gguf
import numpy as np
import safetensors.numpy


REPO = "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored"
REVISION = "e8f8f8e19d6f05dd78541d4a5ab81e3bfd7517fb"
EDIT_SHA = "29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b"
EDIT_FILE = "abliteration_edit.safetensors"
BASE_SHA = (
    "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d",
    "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4",
)
ORION_SHA = "1a4600d6142207bf95741dcc766ef61344971a115c928989956d657c4d567f37"
BASE_KEY = "adapter.nemochonk.gguf_sha256_v1"
LAYERS = range(8, 36)
WIDTH, RANK = 3072, 3


def targets():
    # Logical GGUF blocks, not indices into the original hybrid layer list.
    for i in LAYERS:
        mqa = i in (12, 17, 22, 27, 32)
        yield i, f"blk.{i}.attn_output.weight", 4096 if mqa else 1536
        if i not in (11, 16, 21, 26, 31, 35):
            yield i, f"blk.{i}.ffn_down_shexp.weight", 4096
            yield i, f"blk.{i}.ffn_latent_up.weight", 768


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_edit(path, fetch):
    if fetch and not path.exists():
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{EDIT_FILE}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(1036801)
    else:
        data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == EDIT_SHA, "wrong v2 edit checksum")
    edit = safetensors.numpy.load(data)
    require(set(edit) == {f"{k}.{i}" for i in LAYERS for k in ('B', 's')},
            "incomplete edit")
    for i in LAYERS:
        u, s = edit[f"B.{i}"], edit[f"s.{i}"]
        require(u.shape == (WIDTH, RANK) and s.shape == (RANK,) and
                u.dtype == s.dtype == np.float32 and (s == np.float32(1.15)).all(),
                f"invalid v2 factors for block {i}")
        u = u.astype(np.float64)
        require(np.allclose(u.T @ u, np.eye(RANK), atol=1e-6, rtol=0),
                f"invalid basis for block {i}")
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            f.write(data)
    return edit


def model(paths, expected):
    """Verify every shard and calculate Gufo's full, ordered GGUF identity."""
    require(len(paths) == len(expected), f"expected {len(expected)} model files")
    identity = hashlib.sha256(b"gguf-sha256-v1")
    tensors = {}
    for index, (path, checksum) in enumerate(zip(paths, expected, strict=True)):
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        require(digest == checksum, f"unexpected model checksum: {path.name}")
        identity.update(f":{path.stat().st_size}:{digest}".encode('ascii'))
        reader = gguf.GGUFReader(path)
        if index == 0:
            require(reader.fields['general.architecture'].contents() == 'nemochonk'
                    and reader.fields['nemochonk.block_count'].contents() == 40,
                    "expected the NemoChonk 40-block trunk")
        for tensor in reader.tensors:
            require(tensor.name not in tensors, f"duplicate {tensor.name}")
            tensors[tensor.name] = tensor
    return tensors, identity.hexdigest()


def matrix(tensor, inputs):
    shape = list(tensor.shape)
    require(shape[:2] == [inputs, WIDTH] and all(d == 1 for d in shape[2:])
            and tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0,
            f"unexpected layout: {tensor.name}")
    values = gguf.dequantize(tensor.data, tensor.tensor_type).reshape(WIDTH, inputs)
    require(np.isfinite(values).all(), f"nonfinite weights: {tensor.name}")
    return values.astype(np.float64)


def factors(w, u, s, dtype):
    # W is [out, in]. GGUF stores its fast (input) dimension first.
    a = s[:, None] * (u.T @ w)
    return np.ascontiguousarray(a, dtype=dtype), np.ascontiguousarray(-u, dtype=dtype)


def write_lora(path, identity, pairs):
    writer = gguf.GGUFWriter(path, arch='nemochonk')
    try:
        writer.add_type('adapter')
        writer.add_name('NemoChonk Nano OpenUncensored v2 for Unsloth UD-Q4_K_XL')
        writer.add_string('adapter.type', 'lora')
        writer.add_float32('adapter.lora.alpha', float(RANK))
        writer.add_string(BASE_KEY, identity)
        writer.add_string('adapter.nemochonk.edit_sha256', EDIT_SHA)
        writer.add_string('general.source.url', f'https://huggingface.co/{REPO}/tree/{REVISION}')
        for name, (a, b) in pairs.items():
            writer.add_tensor(f'{name}.lora_a', a)
            writer.add_tensor(f'{name}.lora_b', b)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def verify(path, identity, probes, dtype):
    # Read the actual file, including GGUF tensor order, rank and scalar types.
    reader = gguf.GGUFReader(path)
    require(reader.fields[BASE_KEY].contents() == identity and
            reader.fields['adapter.lora.alpha'].contents() == RANK,
            'incorrect adapter metadata')
    tensors = {t.name: t.data for t in reader.tensors}
    require(len(tensors) == len(reader.tensors) == 144, 'expected 72 complete pairs')
    worst = 0.0
    for _, name, inputs in targets():
        a, b = tensors[name + '.lora_a'], tensors[name + '.lora_b']
        require(a.shape == (RANK, inputs) and b.shape == (WIDTH, RANK)
                and a.dtype == b.dtype == dtype, f'bad factor layout: {name}')
        x = probes[name + '.x'].astype(np.float64)
        delta = probes[name + '.delta']
        got = (x @ a.T) @ b.T
        error = np.linalg.norm(got - delta) / np.linalg.norm(delta)
        require(error < (2e-6 if dtype == np.float32 else 0.003),
                f'wrong projection: {name}, relative error {error}')
        worst = max(worst, float(error))
    return worst


def convert(args):
    dtype = {'f32': np.float32, 'f16': np.float16}[args.dtype]
    edit = read_edit(args.edit, args.fetch_edit)
    paths = sorted(args.base.glob('*-UD-Q4_K_XL-?????-of-00002.gguf'))
    base, identity = model(paths, BASE_SHA)
    reference = model([args.reference], [ORION_SHA])[0] if args.reference else None
    pairs, probes, comparisons = {}, {}, {}
    rng = np.random.default_rng(20261227)
    for i, name, inputs in targets():
        u, s = edit[f'B.{i}'].astype(np.float64), edit[f's.{i}'].astype(np.float64)
        w = matrix(base[name], inputs)
        a, b = pairs[name] = factors(w, u, s, dtype)
        # Compute independently of A and B, projecting the output rather than W.
        x = rng.standard_normal((8, inputs), dtype=np.float32)
        y = x @ w.T
        probes[name + '.x'] = x
        probes[name + '.y'] = y.astype(np.float32)
        probes[name + '.delta'] = (-((y @ u) * s) @ u.T).astype(np.float32)
        if reference is not None:
            # Compare exactly the subspace edited upstream. Independent rounding
            # in Orion also affects the orthogonal complement of this subspace.
            original = u.T @ w
            target = u.T @ matrix(reference[name], inputs)
            adapted = original + (u.T @ b) @ a
            ratio = np.linalg.norm(adapted - target) / np.linalg.norm(original - target)
            require(ratio < 0.05, f'{name} does not match the Orion edit')
            comparisons[name] = float(ratio)
    args.lora.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.lora.parent) as tmp:
        path = Path(tmp) / 'adapter.gguf'
        write_lora(path, identity, pairs)
        error = verify(path, identity, probes, dtype)
        report = dict(base_sha256=BASE_SHA, gufo_base_identity=identity,
                      edit_sha256=EDIT_SHA, rank=RANK, alpha=RANK, dtype=args.dtype,
                      sites=len(pairs), tensors=2 * len(pairs), bytes=path.stat().st_size,
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      probes_per_site=8, max_relative_delta_error=error)
        if comparisons:
            report.update(orion_sha256=ORION_SHA, projected_distance_ratio=comparisons,
                          max_projected_distance_ratio=max(comparisons.values()))
        if args.probes:
            with args.probes.open('xb') as f:
                np.savez(f, **probes)
        # No partial adapter and no replacement of a model or previous result.
        os.link(path, args.lora)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path, help='UD-Q4_K_XL directory')
    parser.add_argument('--edit', type=Path, default=Path('assets/openuncensored') / EDIT_FILE)
    parser.add_argument('--fetch-edit', action='store_true', help='fetch the pinned edit if missing')
    parser.add_argument('--reference', type=Path, help='optional local Orion GGUF for comparison')
    parser.add_argument('--dtype', choices=['f32', 'f16'], default='f32')
    parser.add_argument('--lora', required=True, type=Path, help='new GGUF adapter file')
    parser.add_argument('--probes', type=Path, help='new NPZ with x, y and delta per site')
    args = parser.parse_args()
    if args.lora.exists() or (args.probes and (args.probes.exists() or
                                              args.probes.resolve() == args.lora.resolve())):
        parser.error('specify distinct new output files')
    try:
        print(json.dumps(convert(args), indent=2))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
