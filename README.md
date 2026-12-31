# NemoChonk T4

Run **Mistral 5 Nano Preview (95B-A7B) at Maya-S quality** on a single Tesla T4 with a 409,600-token context. This Linux fork is tuned for one local [Oh My Pi](https://github.com/can1357/oh-my-pi) coding agent. It also serves an OpenAI-compatible API on loopback.

[Install on a T4](tools/nemochonk/t4/INSTALL.md) · [Run and tune](tools/nemochonk/t4/README.md) · [Benchmark details](tools/nemochonk/t4/RESULTS.md) · [Upstream guide](README.upstream.md)

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

## Measured on one Tesla T4

The test machine had 15 GiB of VRAM, a 32-vCPU Xeon Platinum 8259CL and 125 GiB of system RAM. All measurements used the original **Maya-S IQ2_M** GGUF. Performance depends heavily on available CPU time.

| Workload | Measured result | What was checked |
|---|---:|---|
| OMP generation, 53-token prompt | **53.86 tokens/s** | Three runs capped at 512 tokens each |
| Coding with 400k-token prompts | **44.88 tokens/s** | 3,920 generated tokens across three warm requests. All three Python answers parsed |
| OMP read, edit and write | **10.74 s** end to end | Fixed two operators, preserved the tests and wrote a status file |
| Cold OMP input, 400,000 tokens | **775.4 input tokens/s** | Read a file named early in the prompt and returned its contents in 8 min 39 s |
| Follow-up with 400,058 input tokens | **281 ms** of prefill | Reused 400,042 tokens and processed 16 new ones |

Generation rates include reasoning and exclude prompt processing. On the first coding run, concurrent builds and a smaller response limit yielded 19.27 tokens/s. See [the measurements and limitations](tools/nemochonk/t4/RESULTS.md) for controlled comparisons, cache behavior and kernel parity tests.

## Get started

Follow the [installation guide](tools/nemochonk/t4/INSTALL.md) to build for SM75, verify the 38.6 GB model and register the local OMP provider. Once installed, run this from a project directory.

```sh
omp-maya
```

The launcher starts the engine on demand and selects `maya/mistral-maya-s` with low reasoning effort. Use `omp-maya --thinking high` for harder tasks. Your default OMP provider stays unchanged.

```sh
maya-t4 start             # Run the API without opening OMP
maya-t4 status            # Check the model and context size
maya-t4 stats --last 5    # Inspect prompt reuse, generation rates and CPU pressure
maya-t4 stop              # Free the GPU and in-memory cache
```

The [dashboard](http://127.0.0.1:8082/) and API listen on localhost. No API key is required. Other accounts on the same machine can use the endpoint.

```sh
curl -fsS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-maya-s","messages":[{"role":"user","content":"Write a Python function that merges closed intervals."}],"max_tokens":2048}'
```

## What runs where

- **T4** — Specialized [quantized expert kernels](src/nemochonk/gpu/nc_iq_decode.cuh), a [Q8 sparse attention indexer](src/nemochonk/gpu/nc_idx_verify.cuh) and a fully GPU-resident Q8 KV cache. The tested placement kept 2,311 experts in VRAM.
- **Xeon** — 12,025 experts in RAM, AVX-512 BW and VNNI kernels, a packed copy for [batched prompt processing](src/nemochonk/nc_cpu_iq_prefill.inc), and [worker recovery](src/nemochonk/nc_cpu_iq_recovery.inc) for VM contention. No SSD expert reads in this configuration.
- **Drafting** — Native multi-token prediction and prompt lookup with JSON-aware matching for tool calls. The [calibration files](tools/nemochonk/t4/profiles) rank 12,288 draft tokens and guide expert placement. The target verifies proposals with its full 262,144-token vocabulary. This backend does not support DFlash2.
- **Context reuse** — The server keeps conversation snapshots in memory and learns where the instruction changes after a long source prefix. OMP's local profile prevents speculative compaction from triggering another full read at 400k.

This profile serves one text or tool-calling sequence at a time. The **409,600 positions are shared** by instructions, tools, history and output. A 400,000-token templated prompt leaves up to 9,592 response tokens after the engine reserve. The API returned the correct tag at 409,344 input tokens and rejected a 409,715-token input.

## Provenance and licenses

This independent fork starts from [v1.2.48, commit `580ba5b5`](https://github.com/mw00/project-maya/tree/580ba5b5aeb9c1d21c952ab5e4ce896f2374d0a8). The [original guide](README.upstream.md) covers the other engines. See [credits](CREDITS.md), [license coverage](LICENSES.md), the [Mistral engine license](src/nemochonk/LICENSE) and the [MIT license](LICENSE). Obtain the model separately under the [upstream model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
