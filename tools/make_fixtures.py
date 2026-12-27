#!/usr/bin/env python3
"""Deterministic regression data. Never copy these GGUFs to adapters/."""

from pathlib import Path

import gguf
import numpy as np

DEST = Path(__file__).resolve().parents[1] / '.build/fixtures'


def write(name, tensors, alpha):
    path = DEST / f'{name}.gguf'
    with path.open('xb'):
        pass
    writer = gguf.GGUFWriter(path, 'controlvector' if alpha is None else 'nemochonk')
    try:
        if alpha is None:
            writer.add_string('controlvector.model_hint', 'nemochonk')
        else:
            writer.add_type('adapter')
            writer.add_string('adapter.type', 'lora')
            writer.add_float32('adapter.lora.alpha', alpha)
        for key, value in tensors.items():
            writer.add_tensor(key, value)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def main():
    DEST.mkdir(mode=0o700, parents=True, exist_ok=True)
    rng = np.random.default_rng(20261227)

    def rand(*shape):
        return rng.uniform(-0.06, 0.06, size=shape).astype(np.float16)

    for gate, width in [('alpha', 24), ('beta', 72)]:
        pairs = {}
        for i in range(40):
            if i in (3, 7, 12, 17, 22, 27, 32, 36):
                continue
            name = f'blk.{i}.ssm_{gate}.weight'
            pairs[name + '.lora_a'] = rand(1, 3072)
            pairs[name + '.lora_b'] = rand(width, 1)
        write(f'ssm-{gate}', pairs, 4.)
    pairs = {}
    for i in (3, 4):
        for which, inputs, outputs in [('up', 768, 4096), ('down', 4096, 768)]:
            name = f'blk.{i}.ffn_{which}_exps.weight'
            pairs[name + '.lora_a'] = rand(512, 1, inputs)
            pairs[name + '.lora_b'] = rand(512, outputs, 1)
    write('experts', pairs, 1.)
    write('steering', {f'direction.{i}': rng.uniform(-.02, .02, 3072).astype(np.float32)
                       for i in range(40)}, None)
    # Finite factors that overflow in the forward pass, not during loading.
    write('overflow', {
        'blk.0.attn_output.weight.lora_a': np.full((2, 1536), 1e38, np.float32),
        'blk.0.attn_output.weight.lora_b': np.full((3072, 2), 1e38, np.float32),
    }, 1.)


if __name__ == '__main__':
    main()
