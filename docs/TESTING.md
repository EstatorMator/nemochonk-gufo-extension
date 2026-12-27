# Build and test notes

This version uses Gufo's public extension SDK. The compiled module links to Gufo, not a local fork of the host. SDK install builds model targets, not the optional test executables. Use a disposable store, a private test home and the Gufo and model revisions in [README](../README.md). Never mount user records or reuse production caches for tests.

## Host checks

Use a separate, clean Gufo checkout at `3b440f2445c2901626220821dc0f0ebb7b6a52c1`. Set `GUFO` to its absolute path. Install its build dependencies as described by Gufo. Run from this extension's root:

```sh
cmake -S "$GUFO" -B "$GUFO/build/cpu-test" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DENGINE_ENABLE_HIP=OFF -DGUFO_EXTENSIONS=nemochonk_nano -DBUILD_TESTING=ON
cmake --build "$GUFO/build/cpu-test" --target gufo_platform gufo_rust_cargo
./tools/test_cpu.sh "$GUFO"
.venv/bin/python -B tools/test_converter.py
```

The shell runner assumes Gufo's `checked` Rust profile. It compiles separate C++ test programs, not the server. Only these programs link source-checkout test dependencies. Set `SANITIZE=0` to disable address and undefined-behavior checks. Without weights, converter checks skip two file-backed tests. For those, first generate the adapter and probes as in the README. Then run:

```sh
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -B tools/test_converter.py --base "$MODEL_DIR/UD-Q4_K_XL"
./tools/test_cpu.sh "$GUFO" "$MODEL_DIR" "$PWD/adapters/NemoChonk-Uncensored.gguf"
```

The optional fourth argument to `test_cpu.sh` is a directory with the [Orion pre-edited GGUF, MTP and projector](https://huggingface.co/Orion-zhen/NemoChonk-Nano-95B-A7B-Uncensored-Gufo-GGUF). It tests layout and rejection of the wrong base. The converter's optional `--reference` takes the Orion trunk **file**; this comparison is not needed to create the adapter. `docs/conversion.json` records the reference digests, including the optional comparison.

## GPU and server checks

[Install the module](../README.md#install-in-a-separate-store) from a Git archive in a fresh store. Check `gufo diagnose --section extensions --json` for `nemochonk_nano`, `0.4.2` and a `module:` source. No GPU is necessary for the metadata probe. A successful probe is not an inference test.

To build the HIP unit tests, use a *disposable copy* of the pinned Gufo source. Move its `src/models/nemochonk_nano` outside the tree first so only one provider claims the ID. From that checkout, set `EXT` to the clean extension archive's absolute path and `PROBES` to the packed file below:

```sh
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS="$EXT" -DGUFO_EXTENSIONS=nemochonk_nano
cmake --build --preset gpu-test --parallel 4 --target \
  nemochonk_nano_probe_test nemochonk_nano_text_test nemochonk_nano_lora_test nemochonk_nano_lora_kernel_test
ctest --preset gpu-full -R '^nemochonk_nano\.(probe|text|lora|lora_kernel)$' --output-on-failure
build/gpu-test/nemochonk_nano_lora_kernel_test "$PROBES"
```

This CMake recipe is for development; the measured module used the SDK container. The measured standalone HIP test linked `tests/nemochonk_lora_kernel_test.hip`, `nemochonk_lora_kernel.hip` and the pinned Gufo `src/runtime/lora/low_rank.hip` with C++20, `-O2`, `-ftrivial-auto-var-init=pattern` and `--offload-arch=gfx1151`. **See the [rank-512 failure](QUALITY.md#rank-512-matrix-test) before interpreting results.** Generate the optional inputs in the extension workspace:

```sh
mkdir -p .build
.venv/bin/python -B tools/pack_probes.py adapters/NemoChonk-Uncensored.gguf adapters/probes.npz .build/probes.bin
.venv/bin/python -B tools/make_fixtures.py
```

`tools/qa_server.py` is an in-container HTTP driver. It needs Gufo on `PATH`, Python 3, a private loopback network, a writable temporary `/home/gufo` and these read-only mounts:

| Source | Destination |
|---|---|
| Preview model directory | `/models` |
| One locally generated adapter | `/adapter.gguf` |
| Fresh installed extension store | `/store` (set `GUFO_EXTENSIONS_DIR=/store`) |
| `tools/qa_server.py` | `/qa.py` |
| `.build/fixtures` | `/fixtures` for `isolation` and `routing` only |
| Optional Orion directory | `/orion` for `suite` only |

Use a fresh private home for each command. Never use the fixture directory when serving:

```sh
python3 -IB /qa.py release 1 0
python3 -IB /qa.py isolation 1 0
python3 -IB /qa.py routing 1 0
python3 -IB /qa.py soak 40 0
```

`release` compares built-in Gufo and the installed module, with and without MTP. It replaces the process to test disk restore. `suite` adds an Orion comparison. `context` is a separate long-input check. `soak` takes a minimum wave count and minimum seconds. Use an external supervisor for exclusive device access, cooling limits, memory checks, a hard deadline and cleanup. The driver is not a service manager.

## Release procedure

Use [the measurement recipe](BENCHMARKS.md), preserve failures, and compare the measured Git commit with the release. Publish the model lock and MIT notice, not weights, raw requests, private logs, API keys, caches or binaries. Pin a new host revision before an upgrade, rebuild the module, repeat numerical, HTTP, performance and fresh-install checks, then update the version and limitations. Registry submission and GitHub publication are separate manual steps.
