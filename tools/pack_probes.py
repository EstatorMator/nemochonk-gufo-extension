"""Make flat, bounded inputs for the standalone HIP test, not the server."""

import argparse
import struct
from pathlib import Path

import gguf
import numpy as np

from nemochonk import RANK, WIDTH, require, targets


def pack(adapter, probes, output):
    tensors = {t.name: t.data for t in gguf.GGUFReader(adapter).tensors}
    require(len(tensors) == 144, 'expected OpenUncensored rank-3 adapter')
    with np.load(probes, allow_pickle=False) as data, output.open('xb') as f:
        f.write(b'NMP1')
        for _, name, inputs in targets():
            f.write(struct.pack('<I', inputs))
            for arr, shape in ((tensors[name + '.lora_a'], (RANK, inputs)),
                               (tensors[name + '.lora_b'], (WIDTH, RANK)),
                               (data[name + '.x'], (8, inputs)),
                               (data[name + '.y'], (8, WIDTH)),
                               (data[name + '.delta'], (8, WIDTH))):
                require(arr.shape == shape and np.isfinite(arr).all(), name)
                f.write(arr.astype('<f4', copy=False).tobytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('adapter', 'probes', 'output'):
        parser.add_argument(key, type=Path)
    pack(**vars(parser.parse_args()))
