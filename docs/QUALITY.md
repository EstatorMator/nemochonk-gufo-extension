# Quality report — 2026-12-27 UTC

**Scope:** the Linux `gfx1151` module for Gufo 0.45.0 and one OpenUncensored v2 adapter at rank 3. This is not a certification of all LoRAs or a 24-hour endurance result. The combined HIP test was **not green**. [One synthetic rank-512 case failed](#rank-512-matrix-test).

[Reproduction](TESTING.md) · [Timings and configuration](BENCHMARKS.md) · [Conversion data](conversion.json)

## Identity

| Item | Tested value |
|---|---|
| Gufo release | `3b440f2445c2901626220821dc0f0ebb7b6a52c1`, API `0.3.138` |
| Extension source commit | `4afabefc80c3920c004dbf9c632072ca8cb8b70d` |
| Linux amd64 runtime image manifest SHA-256 | `1a01863b63d4342e5c0f2ca0fc2be33e152421cee1f3f1ffc2b1a37603d25946` |
| Installed module SHA-256 | `c6e3b5ed4b12e19705406ba6f41edc66ecbe802956af3fd5271f38b9166d6065` |
| OpenUncensored v2 edit revision | `e8f8f8e19d6f05dd78541d4a5ab81e3bfd7517fb` |
| Adapter SHA-256 | `0ff9b662adcbabdf12b6b8c19b78a4441c3ef1e9965e7b361b31525d2caaef86` |
| Preview model files | [Both trunk shards, Q8_0 MTP and BF16 projector](../models.lock.json), all four SHA-256 values checked |

A clean Git archive installed into an empty store using Gufo's SDK and `--replace-builtin`. The installed source matched the archive. `extension list` reported the replacement ready. `diagnose --section extensions --json` identified the installed module and the available text provider. The SDK build reported warnings about an ignored Clang pragma, kernel occupancy and an unused helper. The isolated installer had no network for registry refresh. Neither the host nor the weights were patched.

## Numerical evidence

- The converter applies the published projection to the **quantized Preview base**, not to the full-precision checkpoint. For each of 72 matrices `W` it stores `A = diag(s) Uᵀ W` and `B = −U`. Rank and alpha are 3. This covers 28 attention outputs, 22 shared FFN outputs and 22 latent outputs. No routed expert or draft weight is changed by this adapter.
- Direct checks projected `W x` before factor serialization. The worst relative delta error after reading the F32 GGUF back was `4.75e-8`. The earlier independent Q8_0 unpack check passed with the same converter, base and probes. A later packaging run of this file-backed test timed out at the shell's 22-second limit; it did not give a new result. The separate packaged saved-file check passed.
- Against the already edited Orion conversion, the maximum ratio of post-edit to pre-edit projected distance was `0.00948` or less over the 72 sites. This measures the edited subspace only. Differences in base quantization remain. It does **not** show identical responses or establish a refusal rate.
- The CPU probe, 14 invalid loader fixtures, LoRA checks and 257 text checks passed. Gufo's standard reader agreed on all 144 tensors and 1,152,000 float values before device upload. The base pin rejected the pre-edited Orion model. The reviewed implementation also passed GCC address/undefined-behavior checks.
- The standalone GPU driver checked eight vectors at each of the 72 real sites with scales 0, 0.5 and 1, in three storage/input modes. Worst relative delta error: `9.958e-7` for F32, `3.925e-4` for half factors and `6.591e-4` for half input and factors. Limits: `1e-5` and `0.003`. These results are for **rank 3**, not the rank-512 case below.

### Rank-512 matrix test

`tests/nemochonk_lora_kernel_test.hip` returned 1. Four rows of a synthetic 17-row, 768-input, 257-output FP16 matrix case exceeded `0.002 × (1 + |reference|)` against an FP64 calculation. The test stops at the first discrepancy in each row. Its printed `ok` line for the shape is not the exit status. The separate byte comparison with Gufo's packed implementation did not fail. The common GPU path uses a scaled FP16 intermediate for each 64 ranks. The original FP64 check omitted that rounding.

| Row, column | Original CPU | CPU with intermediate rounding | Recorded GPU |
|---|---:|---:|---:|
| 3, 119 | −0.017338417 | −0.019438392 | −0.019439340 |
| 6, 7 | 0.260442811 | 0.257645773 | 0.257645130 |
| 8, 38 | 0.363278568 | 0.360476771 | 0.360477210 |
| 15, 166 | −0.115963462 | −0.113502044 | −0.113498690 |

An offline calculation used the same deterministic inputs and rounded each intermediate pass at the scale `2^(14 − floor(log2(max |t|)))` before widening it. For these four logged outputs the residual was at most `3.36e-6`. This explains the discrepancy without changing the measured result. It does not validate the rest of the matrix. Gufo's `TileShape` requires rank above 4; the selected rank-3 adapter cannot enter that path. No GPU retry was made. Do not treat rank 512 as qualified. The separate `test/fp16-reference` branch at `4081e2b02c076c65f5542db61bfadf13dd66f970` contains a test-only proposal. It models the extra intermediate rounding and checks relative L2 error against the original FP64 update as well. The HIP test translation unit compiled offline. CPU-only tie, sign, zero and partial-pass checks passed with GCC and Clang. That branch has not been run on the GPU and does not change this module.

## HTTP and cache checks

The driver compared transient results in memory and retained counts, not generated text or token IDs. Stock matched the built-in provider on 12/12 inputs. An explicit zero matched stock on 12/12, while half and full scales were distinguishable. Three invalid requests were rejected, the stream produced 23 events and three checks after a disconnect matched. This tests recovery, not proof of when the device stopped processing the cancelled work.

- MTP matched 16 scored cases, four greedy cases and two longer cases (5,125 prompt tokens). Four vision-selection checks passed; this tests routing, not image understanding.
- Both stock and the adapted model scored 12/12 on short answers and 8/8 on arithmetic. All three JSON schema and three tool checks passed. Three sampling checks completed. These small fixtures are not a general quality or safety benchmark.
- Three scales had zero hits on first use and 21 each on reuse. A new process restored 13 tokens for each from disk. Six startup/default checks passed. After alternating two distinct 1,044-token histories on **one slot**, both exact restores hit 1,044 tokens and matched no-cache output. A continued turn also hit 1,044 tokens and matched.
- A deliberately overflowing test adapter caused three expected errors. Four healthy checks matched and the worker recovered. Five synthetic expert, SSM and steering registrations changed output consistently; two simultaneous requests using four registrations matched. None of the test adapters belong in a service.

## Eight sessions

With MTP, vision and eight 500,000-token session limits, all **320/320** short requests in 40 waves matched 32 solo baselines, including mixed settings. The 71.46 seconds of concurrent load used 16 generated tokens per request. Median wave duration was 1.502 seconds. Gufo reported 3,212 decode rows in 1,262 submissions and 4,354 cached prompt tokens. No device loss occurred on any of the seven test server instances. Process RSS varied from 482 to 496 MiB; this excludes most GPU allocations. The settled median RSS, thread and descriptor counts did not grow between the two sample windows. No process swap was recorded. This test did not fill the contexts or use the service disk cache.

## Limits and history

The earlier 0.4.1 test matched 4,096/4,096 short requests. It is not a duration or memory result for 0.4.2. The earlier 0.4.0 expert-down fixture exposed a bad routing pointer and that version was withdrawn. The independent converter and GPU evidence above do not establish all architecture paths. There is no 24-hour result, simultaneous fill of eight 500,000-token windows, full functional conformance suite, device-loss recovery trial, Nix build verification or Windows support. Only the installed Linux SDK path was exercised. The source is not an official Gufo release.
