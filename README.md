# inkling-ikv

Pre-compiled `.ikv` KV-cache cartridges and instant multi-file stitching for **Thinking Machines' Inkling 2 Mini** (`inkling2_loop`), built on top of [`inkling-engine`](../inkling-engine).

Compile source files or directories **once** into compact, 4 KiB-aligned `IKV1` cartridges on disk, then mount and stitch arbitrary combinations of cartridges behind any system prompt in milliseconds—skipping full prompt prefill.

## Why Zero-RoPE Inkling Enables `.ikv`

Inkling 2 Mini's architecture (`24` physical → `48` looped layer executions: `40` SWA-1024 + `8` Full-attention slots, width-4 causal convolutions) makes position-independent KV cartridges practical:

1. **Zero RoPE on stored K/V vectors:** Positional bias (`r · B[d]` for `d < 1024`, zero beyond) is applied dynamically at attention time. Stored `(K, V)` vectors are **position-invariant**, so cartridges packed standalone mount and stitch at arbitrary prompt offsets without RoPE de-/re-rotation.
2. **5:1 SWA/Full collapse:** When stitching multiple files `[f1, f2, ..., fn]`, only the trailing `<= 1,024` tokens enter the 40 sliding-window rings. Earlier files mount **only their 8 Full-attention slots** (`~5.3 KiB/tok` in `WHT-K3V2`), skipping SWA I/O and RAM entirely.
3. **Tiny causal conv seam:** Saving the 48-slot width-4 short-conv state at file end costs just `1.83 MiB` (FP16) and cleanly bridges into the question suffix.
4. **OOM-safe `F_NOCACHE` page layout:** All 6 cartridge sections are 4096-byte aligned and opened with `fcntl(fd, F_NOCACHE, 1)` so large 64K–256K archives never bloat macOS unified buffer cache. Full-attention pages are 64-token page-major with compact `144 B` `WHT-2bit` sub-block sketches for demand-paged top-K retrieval.

## Benchmarks

Measured on **Apple M5 Pro (48 GiB)** with `Inkling-2-Mini-Q4_K_M.gguf` via `inkling-ikv check`:

| Benchmark | Quality vs Exact Fresh Prefill | Disk / Memory | Speed |
|---|---|---|---|
| **1-file FP16 roundtrip** | **Bit-exact** (`mean KL 0.000000`, `16/16` argmax) | Archival FP16 | Exact parity check |
| **3-file standalone `WHT-K3V2` stitch** (`seam=0`) | **`32/32` argmax**, `mean KL 0.032`, `6/6` cross-file needles | **`5.8×` smaller** on disk vs FP16 | **`7.52×` faster TTFT** vs fresh prefill |
| **256K-token archive (`WHT-K3V2`)** | Page-major `64`-tok blocks + `WHT-2bit` sketches | **`1.38 GiB` disk** / **`64.2 MiB` RAM mount** | `F_NOCACHE` demand `pread` |

### Storage Codecs (`--kv-bits`)

| Flag | Codec | Full KV Pair | Compression vs FP16 | Notes |
|---|---|---:|---:|---|
| `--kv-bits 3` *(default)* | `WHT_K3V2` | `84 B` (`50 B` K + `34 B` V) | **`6.10×`** | WHT-128 + Rademacher + DC-centered 3-bit K / 2-bit V Lloyd-Max; tiered SWA tail (`WHT_KV2` outer / `WHT_KV4` recent 256) |
| `--kv-bits 4` | `WHT_KV4` | `132 B` (`66 B` K + `66 B` V) | `3.88×` | WHT-128 + Rademacher + 4-bit Lloyd-Max + per-head DC key mean |
| `--kv-bits 16` | `FP16` | `512 B` (`256 B` K + `256 B` V) | `1.00×` | Exact archival FP16 KV + FP32 conv state (bit-exact roundtrip) |

## Build & Usage

Requires macOS on Apple Silicon with Metal 4 and a sibling checkout of `../inkling-engine`.

```sh
cargo build --release

# 1. Pack a file or directory once into a WHT-K3V2 .ikv cartridge
./target/release/inkling-ikv pack -i ../inkling-engine/src/engine.rs -o engine.ikv
./target/release/inkling-ikv pack -i ./my_crate/src -o my_crate.ikv --kv-bits 3 -c 32768

# 2. Inspect cartridge header, sections & compression stats (< 1 ms, CPU-only, no GGUF loaded)
./target/release/inkling-ikv inspect engine.ikv

# 3. Mount & stitch multiple cartridges behind any system prompt and ask a question immediately
./target/release/inkling-ikv read \
  --ikv engine.ikv,session.ikv,tokenizer.ikv \
  --system "You are a concise Rust code analyst." \
  -p "How do Engine::reserve and Session::prefill coordinate KV capacity?"

# 4. Run the empirical GPU parity & 3-file stitching verification suite
./target/release/inkling-ikv check -n 32 -c 8192
```

### Options

| Option | Description |
|---|---|
| `-i, --in PATH` | Input file or directory (`pack`), or `.ikv` path (`inspect`) |
| `-o, --out PATH` | Output `.ikv` file path (`pack`) |
| `--kv-bits 3\|4\|16` | KV codec: `3` = `WHT_K3V2` *(default)*, `4` = `WHT_KV4`, `16` = exact `FP16` |
| `--ikv PATH[,PATH...]` | Comma-separated (or repeatable) `.ikv` cartridges to mount & stitch (`read`) |
| `-p, --prompt TEXT` / `-f FILE` | Question suffix text or file (`read`) |
| `--system TEXT` | Optional system prompt prefilled before the mounted cartridges (`read`) |
| `--seam N` | Boundary tokens recomputed per file seam (default `0`: fastest and lowest KL on `WHT-K3V2`) |
| `-n N` | Max generated tokens (`read`: default `512`; `check`: default `32`) |
| `--temp T` / `--greedy` | Sampling temperature (`read`: default `0.0`, GPU-pipelined greedy) |
| `-m, --model PATH` | GGUF model file (default: LM Studio's `Inkling-2-Mini-Q4_K_M.gguf`) |
| `-c, --ctx N` | Max context length (default `16384`; `check` default `8192`) |

## Architecture & Roadmap

See [DESIGN.md](DESIGN.md) for the full **Shadow `.ikv` Preprocessor & Opaque Harness Serving System** design—covering background `FSEvents` + compile-time idle packing (`256`-token preemptible micro-batches), an opaque OpenAI `/v1/chat/completions` proxy with sub-millisecond Gear/Rabin matching, and 64-agent TokenDance + KVCOMM Master-pool sharing.

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — Copyright (C) 2026 Eris. See [LICENSE](LICENSE) for the full text.

This license covers the source code only; Inkling 2 Mini model weights are not included in this repository and remain under their own terms.
