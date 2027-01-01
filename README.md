# NemoChonk Nano LoRA for Gufo

## Gufo 0.46.0: use built-in support

[Gufo 0.46.0](https://github.com/gufo-org/gufo/releases/tag/v0.46.0) includes [per-request LoRA support](https://github.com/gufo-org/gufo/pull/2639). **Do not install this replacement extension on 0.46.0.** If you used the 0.45.0 instructions below, use a separate, empty extension store for 0.46.0. The command below uses `nemochonk-builtin-046` for this purpose. It leaves the old installation intact.

[Download the adapter and license](#download-the-adapter) and check the SHA-256. You do not need to convert the weights or build the extension. Use the original Unsloth Preview UD-Q4_K_XL base, not the edited Orion model. With the adapter in `adapters/`, start a stock-by-default server:

```sh
GUFO_EXTENSIONS_DIR="$HOME/.local/share/gufo/nemochonk-builtin-046" \
  gufo serve llm --host 127.0.0.1 --port 8080 \
  --model nemochonk-nano-95b-a7b-q4 \
  --lora "$PWD/adapters/NemoChonk-Uncensored.gguf" --lora-init-without-apply
```

The model ID can download the base model, MTP layer and vision projector on first use. Include `"lora": [{"id": 0, "scale": 1}]` in a Chat Completions request to use the adapter. Omit `lora` on the next request for stock. See [Gufo's model guide](https://github.com/gufo-org/gufo/blob/v0.46.0/docs/models/nemochonk-nano.md#lora).

## Gufo 0.45.0: compatibility extension

This community extension adds GGUF LoRA to Gufo's NemoChonk Nano 95B-A7B Preview provider. It keeps Gufo's HTTP API, scheduler, sampler and cache policy. The base weights stay unchanged. It can switch between stock and adapted requests without reloading the model.

- **Maintainer:** NemoChonk LoRA maintainers (this repository's owner; use Issues for support). Not maintained by Gufo, Unsloth, Mistral or OpenUncensored.
- **Supported build:** Linux x86-64, Strix Halo `gfx1151`, [Gufo 0.45.0](https://github.com/gufo-org/gufo/tree/3b440f2445c2901626220821dc0f0ebb7b6a52c1), extension API 0.3.138. Rebuild and recheck after a Gufo update. No Windows claim.
- **Source:** version 0.4.2, derived from [Gufo's MIT-licensed NemoChonk provider](https://github.com/gufo-org/gufo/tree/3b440f2445c2901626220821dc0f0ebb7b6a52c1/src/models/nemochonk_nano). See [LICENSE](LICENSE). Git contains the source only. The [v0.4.2 release](https://github.com/EstatorMator/nemochonk-gufo-extension/releases/tag/v0.4.2) includes the ready-to-use rank-3 adapter, not the base model.

**Test scope:** The rank-3 OpenUncensored adapter passed its numerical checks and 320/320 concurrent request comparisons. A synthetic [rank-512 matrix case failed](docs/QUALITY.md#rank-512-matrix-test). Do not use this report to qualify that path or unattended 24-hour operation.

## Install in a separate store

Use Gufo 0.45.0 with its matching extension SDK and ROCm toolchain. Start in this repository. Export the same `GUFO_EXTENSIONS_DIR` when you serve the model. Install a clean Git snapshot, not a working tree with local weights.

```sh
export GUFO_EXTENSIONS_DIR="$HOME/.local/share/gufo/nemochonk-lora-042"
src=$(mktemp -d)
git archive HEAD | tar -xf - -C "$src"
gufo extension install "$src" --replace-builtin --yes
gufo extension list
gufo diagnose --section extensions --json
```

The name `nemochonk_nano` is intentional. Two providers would claim the same artifact. Use `--replace-builtin` and check for **0.4.2, installed, ready**. Adding this directory alongside the built-in provider with `GUFO_EXTENSION_DIRS` is not equivalent. To revert, stop your own server and start Gufo with a new empty extension store and **without** `--lora`. Keep the old source directory if you intend to use `extension update`. The optional Nix flake wraps the pinned release SDK with the same replacement; the SDK install is the tested path.

## Get the files

The code uses the MIT license. The adapter uses the [Mistral 5 Ecosystem Open-Weight License](docs/WEIGHT-LICENSE.md). Keep the notice with the adapter. See sections 2 and 3 for model-as-a-service and revenue conditions and exceptions.

Get both `UD-Q4_K_XL/` shards, `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` and `mmproj-BF16.gguf` from [Unsloth Preview](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/25d0e9572ce7fec24a70273d1b1e745f5f052290). See [models.lock.json](models.lock.json) for exact names, sizes and hashes. Set `MODEL_DIR` to the directory containing all three components. You can also use `gufo model install nemochonk-nano-95b-a7b-q4`.

### Download the adapter

Save [NemoChonk-Uncensored.gguf](https://github.com/EstatorMator/nemochonk-gufo-extension/releases/download/v0.4.2/NemoChonk-Uncensored.gguf) (4.41 MiB) and [WEIGHT-LICENSE.md](https://github.com/EstatorMator/nemochonk-gufo-extension/releases/download/v0.4.2/WEIGHT-LICENSE.md) in `adapters/`. Check the GGUF from the repository root:

```sh
printf '%s  %s\n' 0ff9b662adcbabdf12b6b8c19b78a4441c3ef1e9965e7b361b31525d2caaef86 adapters/NemoChonk-Uncensored.gguf | sha256sum -c -
```

If the check passes, use the [built-in provider on 0.46.0](#gufo-0460-use-built-in-support) or the [compatibility extension on 0.45.0](#serve-and-select-a-strength). You do not need Python or the converter. Use the specified Preview shards, not the pre-edited Orion model. The adapter already includes the edit strength of 1.15.

### Build the adapter instead (optional)

[The converter](tools/nemochonk.py) uses the [OpenUncensored v2 edit](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/blob/e8f8f8e19d6f05dd78541d4a5ab81e3bfd7517fb/abliteration_edit.safetensors) and the two Preview shards to make the GGUF without changing the model. Use Python 3.11+ with a supported NumPy wheel. `--fetch-edit` only fetches the pinned edit if missing. For offline use, put it in `assets/openuncensored/` and omit that flag.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/nemochonk.py \
  --base "$MODEL_DIR/UD-Q4_K_XL" --fetch-edit --dtype f32 \
  --lora adapters/NemoChonk-Uncensored.gguf --probes adapters/probes.npz
```

The converter checks both shards and the edit before it writes a new rank-3 GGUF. It will not overwrite a file. The `adapter.nemochonk.gguf_sha256_v1` key binds this adapter to the ordered pair of shards. The extension checks that identity at registration. See [conversion results](docs/conversion.json).

## Serve and select a strength

This example is for the **0.45.0 extension** and applies the adapter by default. For stock by default on 0.46.0, use the [built-in provider](#gufo-0460-use-built-in-support).

```sh
gufo serve llm --host 127.0.0.1 --port 8080 \
  --model "$MODEL_DIR"/UD-Q4_K_XL/*-00001-of-00002.gguf \
  --mmproj "$MODEL_DIR/mmproj-BF16.gguf" \
  --speculative mtp --mtp-model "$MODEL_DIR"/mtp-*.gguf \
  --lora "$PWD/adapters/NemoChonk-Uncensored.gguf" \
  --sessions 1 --context 32768
```

This example applies adapter **ID 0 at scale 1** by default. MTP uses the unmodified draft model. The selected trunk verifies its proposals. A changed selection cannot reuse the other selection's cached state.

### Two proxy routes with stock as the default

For one stock route and one adapted route, add `--lora-init-without-apply` to the command above. Keep `--lora` so Gufo still registers the file. Check `GET /lora-adapters` for ID `0` at scale `0`. `GET /v1/models` lists model IDs, not adapter scales. Two aliases on one worker share the same default.

| Chat Completions route | What the proxy sends | Result |
|---|---|---|
| Stock by default | No `lora` field | Stock, unless the client supplied a selection |
| Always stock | Override with `"lora":[{"id":0,"scale":0}]` | Stock even if the client requested the adapter |
| Adapted | Override with `"lora":[{"id":0,"scale":1.0}]` | Full adapter strength |

Use `0.5` for half strength. An empty `lora` list inherits the server default; it does not force stock. Use per-request fields, not global adapter writes, to serve the two routes concurrently. Gufo's Anthropic Messages endpoint ignores `lora`.

## Checks and maintenance

See [quality and limitations](docs/QUALITY.md), [benchmarks](docs/BENCHMARKS.md), [reproduction](docs/TESTING.md) and the [Gufo author guide](https://gufo.blog/docs/0.45.0/writing-extensions). This is a replacement module, not a registry listing. Source and installed binaries have different compatibility requirements.

| Version | Change |
|---|---|
| 0.4.2 | Group matching selections, clear pending verification on failure, reset stale draft history on restore and use more of Gufo's low-rank implementation. |
| 0.4.1 | Fix expert-down route initialization. First qualified OpenUncensored v2 build. |
| 0.4.0 | Withdrawn: an expert-down fixture exposed an unset pointer. Do not use. |
