# NemoChonk Nano LoRA measurements

[Benchmark recipe](artifacts/bench.json) · [Quality and limits](QUALITY.md)

**Gufo 0.45.0**, `3b440f2445c2901626220821dc0f0ebb7b6a52c1`, with `nemochonk_nano` **0.4.2** from `4afabefc80c3920c004dbf9c632072ca8cb8b70d`. Linux, Strix Halo `gfx1151`, Quiet profile. Unsloth Preview UD-Q4_K_XL with OpenUncensored v2 (rank 3, scale 1). One discarded warm-up and one measured sample per point. Not a capacity guarantee. No llama.cpp comparison was run. Empty comparison cells are not zeros.

[Gufo benchmark data](benchmarks.json) contains seven measured results. `max_context` denotes the model's native limit, **not** a tested session size. Gufo's profile also lists single-request AR, concurrent MTP, cold loading and device-global memory; their unmeasured entries are `todo`. The separate test of eight sessions used 500,000-token limits. No global memory cache flush or system tuning was used for this benchmark.

## One request with MTP

Target: 2,048 new input tokens and 128 output tokens, 32,768 context. Depth is the cached prefix, not the final length. Gufo calibrated the input lengths with a tolerance of at least 32 tokens. The first depth-zero calibration had 2,015 new tokens, so the runner adjusted the input before measuring.

<!-- bench:single-drafter -->
| NemoChonk Nano 95B-A7B Preview + OpenUncensored v2 MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg (tok/s) | llama.cpp AR tg (tok/s) | Gain vs llama.cpp AR |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1836.20 | 66.75 | TODO | TODO |
| 4,096 | 1777.65 | 67.13 | TODO | TODO |
| 16,384 | 1741.87 | 61.20 | TODO | TODO |
<!-- /bench -->

## Concurrent requests without MTP

Gufo's `multi-ar` test prepares all sessions first. The same prose workload uses 2,048 prompt and 128 output tokens with a 4,096 context per session. The table sums individual decode rates. This is not a common-clock measure of sustained throughput, and it does not include prompt time.

<!-- bench:multi-ar -->
| NemoChonk Nano 95B-A7B Preview + OpenUncensored v2 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 41.34 | TODO | TODO |
| 2 | 75.84 | TODO | TODO |
| 4 | 134.47 | TODO | TODO |
| 8 | 200.37 | TODO | TODO |
<!-- /bench -->

## Reproduction

Use Gufo's `tools/bench/model-bench.py` in its clean pinned source checkout, a private network namespace, the module store at `/store` and the generated LoRA at `/adapter.gguf`. Set `DOCS` to a writable copy of the extension `docs/`, `MODEL_DIR` to the Preview directory and `BENCH_LOG` to an empty private output directory. Set `REV` to the full Git commit of the code being measured, not a release ID from a different tree. The following tables do not need a system cache drop.

```sh
export GUFO_EXTENSIONS_DIR=/store
python3 -IB tools/bench/model-bench.py --model nemochonk-nano-95b-a7b-q4 \
  --bench-dir "$DOCS" --extension "nemochonk_nano=0.4.2@$REV" \
  --gufo /bin/gufo --log-dir "$BENCH_LOG" \
  --gguf "$MODEL_DIR"/UD-Q4_K_XL/*-00001-of-00002.gguf --mtp "$MODEL_DIR"/mtp-*.gguf \
  run --target gufo --table single-drafter --table multi-ar --base 3b440f2445c2901626220821dc0f0ebb7b6a52c1
python3 -IB tools/bench/model-bench.py --model nemochonk-nano-95b-a7b-q4 \
  --bench-dir "$DOCS" render --no-charts
```

## Historical 240K comparison — 0.4.1 only

These earlier measurements are **not 0.4.2 performance claims**. All three arms used Quiet, Preview, native MTP and vision, 8 × 500,000 context, 8 GiB RAM and 500 GiB disk limits. Each request started with 208,000 cached tokens, processed 32,000 fresh ones and generated 2,048 tokens. For two or more requests, count output between the last first token and the first last token on a shared clock. At concurrency one, use the first-to-last interval. One group per combination. The final column includes both prompt and generation time with the adapter active.

| Concurrent | Built-in tok/s | 0.4.1 scale 0 tok/s | 0.4.1 scale 1 tok/s | Scale 1 group seconds |
|---:|---:|---:|---:|---:|
| 1 | 73.81 | 74.25 | 67.83 | 51.78 |
| 2 | 95.52 | 96.31 | 144.56 | 74.19 |
| 4 | 117.84 | 118.06 | 127.59 | 160.88 |
| 8 | 136.35 | 138.19 | 132.16 | 301.97 |

At eight requests, full strength lowered the measured rate by 3.1% versus the built-in provider. The two-request result is a single observation, not evidence that the adapter generally speeds up generation. Do not compare this table directly with a sum of rates or a short-context test.
