# Run and tune NemoChonk T4

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

[Install](INSTALL.md) · [Overview](../../../README.md) · [Measurements](RESULTS.md)

This setup targets one coding agent on a 15 GiB Tesla T4 and a 125 GiB Xeon host. It uses the original Maya-S IQ2_M GGUF and its built-in multi-token predictor. Project Maya's NemoChonk engine supports MTP and prompt lookup. The DFlash2 implementation in this checkout targets other architectures.

## Run

Run `omp-maya` in your project directory. It checks the local engine and starts it if necessary, including after a reboot. The server continues in the `maya-t4` tmux session after OMP exits. It uses about 14,200 MiB of GPU memory on this host. Use `maya-t4 stop` to free that memory.

- `omp-maya` opens OMP with the local model, offline auxiliary services and low reasoning effort. Use `--thinking high` or `--thinking max` for harder problems.
- `maya-t4 status` checks the model name, load state and advertised context. Use `maya-t4 start`, `maya-t4 stop`, `maya-t4 restart` and `maya-t4 logs` to manage the server in tmux.
- `maya-t4 stats` displays current progress and the last ten successful requests without asking the model to generate anything. Use `maya-t4 stats --last 3` for a shorter report. The aggregate divides generated tokens by generation time and excludes single-token requests. The CPU pressure reading is the Linux ten-second average for time when at least one runnable task on the host waited for a CPU. Heavy parallel builds can slow the CPU expert kernels considerably.
- `omp --offline --model maya/mistral-maya-s --thinking low` selects the same provider directly while the server is running. The other OMP providers and the user's default remain available.
- The model ID is `mistral-maya-s` at `http://127.0.0.1:8082/v1`. The dashboard is at `http://127.0.0.1:8082/`. The loopback server has no API key requirement. Other users on this host can access it.

The 409,600-token limit includes the chat template, instructions, tools, history and reply. OMP can request up to 16,384 output tokens. The launcher sets OMP's compaction threshold to 405,504 tokens and reserves 4,096 tokens in `omp.yml`. It disables speculative summaries that can otherwise queue a second long read on this one-slot server. Direct OMP launches keep the existing compaction settings. Maya caps the reply to the remaining space, with eight positions reserved. A 400,000-token prompt leaves up to 9,592 output tokens. Oversized prompts are rejected without trimming input. This profile serves text and tool calls, with one sequence at a time. The Q8 KV cache stays in VRAM. Expert weights are split across VRAM and RAM.

## Verify

Run these commands from the repository. Use `../venv/bin/python tools/nemochonk/t4/test_profile.py` for an offline check of the configuration and calibration files. The short Python API test checks a tool call and the model's use of the tool result. The long test measures retrieval from a 400,000-token prompt made of repository files. It checks the templated count via `/tokenize` and the actual prompt usage via `/v1/chat/completions`. It also checks a follow-up, a branch at 409,344 tokens and rejection of an oversized prompt. These tests occupy the engine and change the active prompt cache.

```sh
maya-t4 status
tools/nemochonk/t4/check-omp.sh
tools/nemochonk/t4/check-omp.sh --workflow
../venv/bin/python tools/nemochonk/t4/check.py
../venv/bin/python tools/nemochonk/t4/check.py --long --code
../venv/bin/python tools/nemochonk/t4/check_omp_long.py
```

The OMP smoke test creates a temporary Python file, allows OMP to use its read and edit tools, then verifies the exact bytes of the fix. The `--workflow` version checks a two-file interval bug and a separate status file created with the write tool. The temporary directory is removed at exit.

Use `check.py --code` to time three coding instructions at the end of the same repository archive. It checks Python syntax without executing generated code. Running it immediately after `--long` allows the engine to reuse the archive. The timing output includes cache reuse, input processing, reasoning and answer generation. Compare runs under similar CPU load since the Xeon shares the inference work with the T4.

The long OMP test generates a new receipt and a 400,000-token report containing its path. It uses a temporary OMP home and a loopback sizing endpoint, then switches to the installed Maya provider. It checks that OMP recovers the receipt via the read tool and that the engine records an untrimmed prompt and a continuation. Use `--size-only` for a CPU-only request check. Each live 400k test occupies the server for roughly nine to ten minutes on a quiet host.

## Measure OMP performance

With the server running, these commands repeat the short generation and source-prefix benchmarks in [RESULTS.md](RESULTS.md). Run them from the repository. The first caps each response at 512 tokens. The second tests first-token latency as OMP changes the end of a 32,000-byte source excerpt.

```sh
omp bench maya/mistral-maya-s --profile generation --par 1 --runs 3 --max-tokens 512 \
  --prompt 'Implement a small Python package with a bounded thread pool and cancellation, plus a command-line interface and thorough tests. Be specific and give the source code.'
omp bench maya/mistral-maya-s --cache --cache-prefix-file src/nemochonk/nc_model.cpp \
  --cache-prefix-bytes 32000 --cache-pairs 2 --par 1 --max-tokens 96
```

## Rebuild after a change

The [installation guide](INSTALL.md) describes the directory layout. Run these commands in the checkout with the CUDA toolkit on your search path. Restarting clears the in-memory cache. Rebuild for the native CPU when you change hosts.

```sh
../venv/bin/python tools/nemochonk/t4/prepare.py
tools/nemochonk/t4/build.sh
maya-t4 restart
```

The launcher writes `../run/live.json` from `configure.py` each time it starts the engine. Edit the source profile to change persistent settings. The OMP provider entry is in `~/.omp/agent/models.yml`. A copy is next to this file. The commands in `~/.local/bin/` are links to `maya-t4` in this directory.

## What the profile changes

- The CPU pool uses 30 threads, filling the 16 separate L2 caches before adding their sibling threads. `MAYA_NC_CPU_FLOW=2` starts experts with more work first and prioritizes unfinished up projections. Set it to `1` for Maya's standard scheduling.
- `MAYA_NC_Q8_T4=1` lets large prompt batches reuse a 12 MiB strip of dequantized Q8 projection weights for cuBLAS. It uses FP16 inputs with FP32 accumulation on the T4. The existing path handles short requests and unsupported shapes.
- `MAYA_NC_IQ_CPU_TIER=avx512bw` enables the Xeon AVX-512 BW and VNNI kernels. The single-token IQ2_S path keeps its two-row AVX2 loop. `MAYA_NC_IQ_PREFILL_PACK=1` adds a lossless CPU copy for large prompt batches with static RAM slots. Disable this last option to recover roughly 32 GiB of RAM.
- `MAYA_NC_IQ_FIXED=1` selects specialized CUDA projections for 768 × 4,096 experts. `MAYA_NC_IDX_FAST=1` enables the fused sparse indexer for resident prompts. With `MAYA_NC_IDX_T4=1`, the T4 groups all four attention heads in a single lane and processes the first 16,384 keys in contiguous stripes. `MAYA_NC_IDX_VERIFY=1` enables the register-based Q8 scoring path for decoding and checking proposals.
- `MAYA_NC_MTP_DRAFT_VOCAB` controls the number of Q8 output rows the single-GPU MTP drafter reads. The bundled [omp-draft.bin](profiles/omp-draft.bin) contains 12,288 token IDs ranked using generated coding examples and Maya's vocabulary list. Its last 2,048 slots adapt to the session. If this file is missing, the launcher uses 16,384 rows from Maya's list. The target model retains all 262,144 rows and verifies the suggestions.
- `MAYA_NC_LOOKUP_JSON=2` uses the unescaped text of tool arguments to find copies of earlier source text. It searches up to 256 KiB before the current string. These are proposals that pass through the same verifier. Set it to `1` for the original token-based anchors.
- `MAYA_NC_CPU_RECOVERY=auto` checks Linux CPU steal time at most twice a second. Above 2%, it uses a second pool of up to 24 threads for small expert batches for at least 30 seconds. Workers may redo delayed calculations. Only the first completed result for each job is committed. This requires the prepared CPU weights. Set it to `0` to disable recovery or a positive thread count to force it.
- Expert placement uses the bundled [aggregate router counts](profiles/omp.eprof). The engine can start without it. `MAYA_NC_SLOT_FILE=off` keeps the engine's conversation snapshots in memory. Stopping the service releases the cache. OMP manages its own chat history independently.

The [two calibration files](profiles/README.md) ship with the checkout. A file of the same name under `../models/` overrides the bundled version.

Use [the measurement notes](RESULTS.md) to interpret the tests. To check the kernel math while the service is stopped, run the following from the repository.

```sh
MAYA_NC_IQ_CPU_TIER=avx512bw MAYA_NC_IQ_FIXED=1 build-sm75/nc_test_iq_gpu
MAYA_NC_IQ_FIXED=1 build-sm75/nc_test_iq_gpu --bench-decode
../venv/bin/python -m unittest serve.test_nemochonk_frontend serve.test_prompt_memo
```

For an end-to-end parity check with the same model weights and router placement, stop the service and run `../venv/bin/python tools/nemochonk/t4/parity.py`. It compares greedy output IDs and ordered selection records from the regular and optimized kernels. Add `--all-windows` to cover fixed verification windows from one to eight rows. Add `--force-recovery` to test the worker pool on a quiet host. The CPU and GPU kernel tests are separate from this check. The parity run disables automatic prefill staging because startup calibration can change which device evaluates an expert.

For a new text span of at least 1,024 tokens, `MAYA_NC_SNAPSHOT_TAIL=64` asks the engine to save points 64 and 256 tokens from the end. When you revise the instruction after a long file, the engine can also learn the exact boundary on the next read. It checks the input tokens before reusing state, skips these splits on ordinary short appends and honors explicit restore positions.
