# Mistral 5 Nano performance on this host

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

The baseline checkout was Project Maya v1.2.48 at `580ba5b5`. Measurements use the pinned Maya-S file unless a comparison explicitly names another quant. The host had one Tesla T4 and a Xeon Platinum 8259CL. The build targets SM75 with CUDA 13.2. The engine has one conversation slot and a 409,600-token Q8 KV allocation, including the MTP state when enabled. The runs used real weights. Rates count generated tokens including reasoning, excluding prompt processing. Aggregate rates divide total generated tokens by total decode time.

**Start with the final measurements** · [OMP](#final-client-benchmark) · [Context limit](#final-http-context-checks) · [400k coding](#generating-code-with-400k-inputs) · [Tool workflows](#omp-tool-workflows)

The early comparisons below explain the tuning decisions. For commands that reproduce the final workloads see the [runtime guide](README.md#verify).

## Controlled checks

| Change | Test | Before | After |
|---|---|---:|---:|
| Fixed-size CUDA expert projections | 960 greedy tokens, five prompts including three with the OMP tools | 44.24 t/s | 45.44 t/s |
| Register-tiled Q8 indexer for verification | 512 greedy tokens, 405,559-token coding prompt | 37.51 t/s | 44.18 t/s |
| Fused prompt indexer for resident Q8 | Extension from 404,480 to 408,914 tokens with selection logging and snapshot restoration | 15.33 s | 14.57 s |
| T4 query layout and dense first-slice selection | Same extension, 4,434 new tokens | 14.57 s | 13.26 s |
| HTTP prompt preprocessing | 374,605 tokens from the repository, CPU profiling enabled | 6.57 s | 1.01 s |
| First appended turn, frontend only | Same archive with a short follow-up | 4.11 s | 0.034 s |

The first two comparisons used a fixed placement profile, three-row verification and a fixed draft policy. The first disabled prefill staging to keep CPU and GPU placement consistent. Both generated identical token IDs with the optimization on and off. The second reused 405,504 tokens. The fused prefill test matched all 40,041 per-row selection checks and the 16 generated token IDs. The tokenizer tests compared the entire token sequence, including markers embedded in source code. The timings cover different parts of inference and cannot be added together.

The T4-specific pass also matched the 40,041 ordered selection records and all 16 generated IDs. Scoring and selecting index rows took 3.64 s on the reference path, 2.87 s with the first fusion and 2.03 s after changing the query layout and loading the dense first slice in coalesced stripes. This breakdown comes from CUDA events internal to the engine.

## Coding workload

A local OMP 19.8.16 request from a disposable workspace supplied the system prompt and 11 tool definitions. The chat template, sampling and routing ran through the NemoChonk engine. A four-task coding set covered implementation, editing a file after a read result, review and a write request. Held-out tasks used Go, TypeScript, SQL and a test-writing request. A separate five-turn set tested full read, edit, implementation, explanation and write responses instead of fixed-length samples.

| Experiment | No drafting | Two-row verification, confidence ≥ 0.25 | Adaptive |
|---|---:|---:|---:|
| Held-out tasks, up to 224 tokens each | 34.58 t/s | 42.12 t/s | 46.21 t/s |
| Five complete responses | 34.99 t/s | 45.95 t/s | — |

The sampled runs used temperature 0.2, top-p 0.95, low reasoning and a fixed seed. Drafting uses rejection sampling, so the answers and lengths can differ. The five complete responses produced 3,549 tokens without drafting and 1,995 with drafting. The observed rate depends on the mix of reasoning, code and copied text.

The 9,189-token implementation prompt read at 817 t/s with a 2,048-token batch and a 5,400 MiB GPU expert cache. Increasing the batch to 4,096 with a 4,900 MiB expert cache yielded 862 t/s over two uncached reads. A 6,200 MiB expert cache reduced the automatic prompt batch to 64 and dropped prompt speed to 235 t/s.

For comparison, eight trials varied the relative cost of CPU work in the offload scheduler. Each trial processed the 9,189-token prompt twice without reuse. The original calibration gave 867 t/s, the setting that nearly disabled temporary GPU transfers gave 717 t/s and the heaviest transfers gave 826 t/s. The profile retains the calibrated scheduler.

## Q8 prompt projections

Each row used 30 CPU threads and three uncached 9,189-token reads. Automatic expert staging was enabled. The smaller cuBLAS buffer was chosen because the fastest two options differed by just 1.1 t/s. The selected path dequantizes each strip once per batch. It preserves the model's Q8 weights and FP32 accumulation.

| Implementation | Temporary space | Input tokens/s |
|---|---:|---:|
| Original WMMA | — | 880.6 |
| cuBLASLt | 24 MiB | 918.5 |
| cuBLAS algorithm 6 | 12 MiB | 924.9 |
| cuBLASLt | 72 MiB | 926.0 |
| Custom Turing matrix instructions | — | 906.8 |
| Custom instructions with direct stores | — | 912.4 |
| Original WMMA repeat | — | 882.3 |

The two custom implementations used a 24 MiB cuBLAS fallback for partial tiles. In a separate two-read test with fixed expert placement, the 12 MiB implementation matched 129,092 ordered attention records and 64 generated token IDs.

For a combined check, the real model processed 16,949 input tokens with expert staging disabled and attention logging enabled. A 96-token greedy generation was followed by eight 24-token generations at verification widths 1 through 8. The initial prompt read took 42.13 s with the reference kernels and 32.75 s with the optimized kernels. All 288 output token IDs and 138,326 ordered selection records matched. These instrumented times include the cost of checking and writing the records.

## Long-context checks

On the T4, the first dense 16,384-key slice can be scored without a running threshold. Streaming its scores in contiguous stripes kept the ordering identical to the original selector. A repeat of the three-row verification benchmark at 405,559 tokens generated the same 512 tokens at 47.31 t/s. Three alternatives using groups of eight threads reached 46.04, 46.27 and 46.79 t/s, so the current profile uses full warps.

An early optimized build read 400,000 tokens from a repository archive in 745.1 seconds (536.8 t/s) and recovered an exact, previously inserted tag. A continuation of 400,051 input tokens reused 400,009 and returned its first token in 0.63 s. This generation was capped at 768 tokens and ended during reasoning. The archive extended to 409,344 tokens also returned the right tag, with 399,360 reused. A separate coding turn with 405,559 input tokens finished naturally after 570 generated tokens at 36.9 t/s. Its Python merge function passed the three supplied assertions and 1,000 additional randomized cases.

## OMP client measurements

The client selected `maya/mistral-maya-s` on loopback. In a scratch directory, OMP read a file, replaced subtraction with addition using the edit tool and returned a final answer. A byte comparison confirmed that just the intended character changed. The edit request reused 3,533 of 3,560 input tokens.

The following generation benchmark uses OMP's own HTTP timing, one client and no parallel work. Its 53-token prompt asks for Python and tests. The same short prompt is sent three times.

```sh
omp bench maya/mistral-maya-s --profile generation --par 1 --runs 3 --max-tokens 512 --json \
  --prompt 'Implement a small Python package with a bounded thread pool and cancellation, plus a command-line interface and thorough tests. Be specific and give the source code.'
```

| Run | Time to first token | Generation | End to end |
|---|---:|---:|---:|
| 1 | 882 ms | 47.78 t/s | 44.14 t/s |
| 2 | 87 ms | 50.34 t/s | 49.91 t/s |
| 3 | 87 ms | 49.27 t/s | 48.86 t/s |

The three runs generated all 1,536 requested tokens in 31.28 seconds of generation time (49.11 t/s). The longer tool prompts in the coding set better represent agent turns.

The first run after a VM reboot used 30 threads, the 12,288-row draft list and the new Q8 prefill and expert kernels. OMP measured 51.02, 54.30 and 52.45 t/s on the same three 512-token requests. The aggregate was **52.56 tokens/s**. First tokens arrived in 795, 82 and 83 ms. This is a client measurement across sampled generations. Rebooting also changed host contention, so the entire gain cannot be attributed to the kernels.

After adding the extra restore point and dispatching CPU work earlier, the same generation command measured 47.64, 50.65 and 53.66 t/s, or 50.54 t/s overall. Sampling varies between runs. The clearest improvement was in the following OMP prompt reuse test.

```sh
omp bench maya/mistral-maya-s --cache --cache-prefix-file src/nemochonk/nc_model.cpp \
  --cache-prefix-bytes 32000 --cache-pairs 2 --par 1 --max-tokens 96 --json
```

| 10.2k-token prompt | Cold first token | Three warm first tokens |
|---|---:|---:|
| Original snapshot spacing | 11.65 s | 2,755 / 2,753 / 2,824 ms |
| Extra restore point 64 tokens from the end | 12.01 s | 426 / 433 / 437 ms |

In a separate test alternating between two conversations, both produced the expected distinct tags on both visits. The second visits reused 6,715 of 6,716 and 4,891 of 4,892 tokens.

## Choice of weights

The eight coding prompts were also run on Maya-M IQ3_S, with the same 4,900 MiB expert cache, 4,096-row prompt batch, 24 CPU threads and a 256-token generation limit per prompt. Maya-S generated 2,029 tokens at 44.22 t/s. Maya-M generated 1,972 at 42.86 t/s. The first uncached prompt ran at 856 and 819 t/s respectively. The launcher uses Maya-S for speed. These tests measure throughput only.

## HTTP at 400,000 tokens

With the 4,096-token batch and 4,900 MiB expert cache, the API counted a templated 400,000-token repository prompt, matched its early verification tag and returned a normal stop. The original request specified a 16,384-token answer cap. The server preserved every input token and applied its available output budget.

| Turn | Input | Reused | Fresh input | Prefill | Output | Generation |
|---|---:|---:|---:|---:|---:|---:|
| Retrieval | 400,000 | 0 | 400,000 | 602.38 s | 9 | 40.9 t/s |
| Python follow-up | 400,041 | 400,008 | 33 | 0.38 s | 490 | 42.4 t/s |

The cold prompt averaged 664.0 input tokens/s. The follow-up took 12.01 s end to end and included the recovered tag in the requested Python example. A separate fixed-seed 512-token comparison at 405,559 tokens measured 37.51 t/s with the original scorer, 44.18 with the register tile, and 46.40 after splitting the work between head groups. All three runs generated identical tokens and accepted 300 of 376 proposals.

## Tool result latency

These are median engine prompt times in milliseconds with exactly 9,150 cached OMP tokens. Each input had different text following the instruction marker. The first uncached request was excluded, leaving five observations at each size except four at size 12. The final column uses both the specialized kernel and early CPU dispatch. All 64 warm requests produced matching first-token IDs in all three configurations.

| New tokens | Original routing | Fixed-size IQ kernel | Early CPU dispatch |
|---:|---:|---:|---:|
| 8 | 129.4 | 124.5 | 126.7 |
| 16 | 222.4 | 213.6 | 190.7 |
| 24 | 272.1 | 258.5 | 228.6 |
| 32 | 304.4 | 285.2 | 257.5 |
| 64 | 431.5 | 405.7 | 370.1 |
| 96 | 538.6 | 531.0 | 459.2 |
| 128 | 705.8 | 657.8 | 553.0 |
| 256 | 696.3 | 689.7 | 688.1 |
| 512 | 981.0 | 1,042.5 | 988.5 |

A second comparison changed the final 16, 32, 64, 96, 128 or 256 tokens after a 1,536-token source excerpt and an OMP prefix. Each length had one initial read and four revisions, for 30 requests in total. All variants returned the same first token IDs. These are engine prompt times with automatic expert staging disabled.

| Restore points | 24 revisions | All 30 prompts |
|---|---:|---:|
| Fixed 64-token offset | 50.03 s | 83.96 s |
| 128 plus learned boundary | 14.52 s | 48.17 s |
| 256 plus learned boundary | 13.13 s | 47.72 s |
| 64 and 256 plus learned boundary | 11.73 s | 46.53 s |
| 24, 64 and 256 plus learned boundary | 11.68 s | 48.39 s |

The launcher uses the two fixed offsets with the learned boundary. There is an extra prefill split when a new boundary is learned. One-off revisions can take longer.

## Thread placement and drafting

A fixed greedy run on three short prompts generated the same 529 tokens in all 18 configurations. This run used a three-row verification window with a 0.45 confidence cutoff, disabled automatic expert staging, and excluded startup and prompt time. The first and last trials used 24 CPU threads.

| Threads | 16 | 20 | 22 | 24 | 26 | 28 | 30 | 32 | 24 repeat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tokens/s | 46.26 | 47.10 | 46.32 | 47.82 | 47.99 | 50.01 | 50.91 | 49.75 | 47.71 |

Two separate randomized runs each compared six draft settings on eight OMP prompts and three seeds with a 256-token limit. The best setting common to both runs used increasing confidence cutoffs and stopped proposing after uncertain tokens. Over the two runs it averaged 46.39 t/s versus 45.63 for adaptive MTP. A paired bootstrap over the 24 prompt and seed combinations gave a 95% interval of −0.03% to +3.29% for the difference. This is an exploratory comparison because the settings were chosen after earlier tests. Extending the limit to six proposals for confident tokens averaged 44.88 t/s in the second run.

## Contention and tool arguments

During a period of high CPU steal time on this VM, Linux reported intervals over 20%. A 30-thread short benchmark that had reached 53.97 t/s dropped to 13.27 t/s. Restricting work to less-contended CPUs recovered 28.18 t/s with 10 threads and 28.22 with 12. The latter trials used 209 tokens, so they are diagnostics across changing host conditions.

The recovery prototype repeated a 401-token test at 34.95 t/s with 24 workers under contention. Each of 12, 18, 24 and 30 workers produced the same tokens as the earlier 52.56 t/s run on a quiet host. All 540 synthetic CPU comparisons matched the regular expert path bit for bit. When the machine is quiet, automatic mode leaves the original thread pool in use.

Two JSON and two Python write requests were also run under contention. Fixed token anchors took 112.79 s of generation time. Adding byte suffix matches and approximating Tekken piece boundaries took 72.81 s. All 1,895 output tokens and all four requested files matched. The benefit came from JSON. On the first JSON request, 613 of 614 lookup suggestions were accepted, versus 253 of 426 with fixed token anchors. The Python requests took 20.66 s combined versus 18.03 s previously.

## OMP at the context limit

The first post-reboot OMP tool test supplied a 400,000-token batch report. A record near the start gave the location of a temporary receipt. The expected answer was stored only in that file. The engine processed all 400,000 input tokens from scratch in 514.32 seconds (777.7 input tokens/s). OMP's previous 400,000-token threshold triggered a speculative compaction request after the read call. That summary was cancelled, and the local profile moved its threshold to 405,504 and disabled speculative summaries.

The retry reused 399,999 tokens. OMP read the receipt and returned its exact verification token in 4.22 seconds overall. The second call reused 400,042 of 400,058 prompt tokens.

On two separate OMP write requests with source text provided, the local agent reproduced a 1,926-byte JSON file and a 448-byte Python file exactly. The tool-call generations measured 99.6 and 76.9 t/s respectively. Those rates include copying via prompt lookup. The complete requests took 15.45 and 4.19 seconds including prompt processing, tool execution and the short final answer.

## Post-reboot verification

The shared codebook kernel was tested again without the earlier CPU contention. Four greedy coding prompts each generated 320 tokens. The aligned version took 26.61 seconds and the shared version took 25.82 seconds, or 48.11 and 49.57 t/s. All 1,280 token IDs matched. These runs held expert placement and the verification window fixed. They isolate the codebook change from improvements due to the reboot.

The release run of `parity.py --all-windows --force-recovery` matched 288 output token IDs and 138,350 selection records at a 16,949-token prompt. Its initial read took 31.97 s with the optimizations and 42.55 s on the reference path. Selection logging and fixed routing make these diagnostic timings different from normal service performance.

## Choosing the local OMP profile

The final selection used the same eight prompts on an otherwise quiet T4. They cover Rust, a Python write request, SQL, TypeScript, Go, C, a Python function and a patch request. The engine sampled at temperature 0.2 and top-p 0.95 with a fixed seed. These runs capped generation at 256 tokens per prompt. Seven of the eight responses in each run reached the cap. They measure generation speed rather than task completion.

| Change from selected profile | Output tokens | Generation |
|---|---:|---:|
| Bundled 16,384-row draft vocabulary | 1,918 | 51.02 t/s |
| Local 12,288-row list and calibrated placement | 1,918 | 52.31 t/s |
| More GPU slots for early expert layers | 1,894 | 52.64 t/s |
| More GPU slots for the MTP layer | 1,841 | 51.72 t/s |
| Experimental confidence cutoff | 1,933 | 51.19 t/s |
| Repeat of the selected configuration | 1,918 | 52.49 t/s |

The repeated configuration matched all 1,918 output token IDs. Shifting expert placement can change the output because the CPU and GPU use different arithmetic. The small advantage of reserving extra slots for early layers was within run-to-run variation, so the local provider keeps the original calibrated routing profile.

A separate set of 20 full-response task pairs used a 3,072-token ceiling and all stopped naturally. Adaptive MTP averaged 53.05 t/s and the experimental cutoff averaged 53.65 t/s. The cutoff generated longer answers in aggregate, taking 156.7 seconds of generation versus 148.0 seconds. It remains disabled by default.

## Final client benchmark

The linked release binary completed the local OMP read and edit check. On the three-run OMP generation benchmark, it produced 1,536 tokens in 28.519 seconds of generation time, or 53.86 t/s. The first run reached 51.43 t/s and the warm runs reached 53.47 and 56.97. Time to first token was 649, 81 and 81 ms respectively. This prompt is 53 tokens long. On the separate 10k-token source-prefix benchmark the three warm requests took 443, 540 and 331 ms to their first token. During 30 minutes of post-reboot monitoring, the VM reported about 0.15% CPU steal on average.

With the final build and launcher settings, the receipt check was repeated with a fresh path and answer. The first CLI request used exactly 400,000 input tokens and zero cached tokens. It processed the input in 515.88 seconds (775.4 input tokens/s), generated 43 tokens at 46.1 t/s and issued the read call. The follow-up reused 400,042 of 400,058 tokens. Processing the 16 new input tokens took 281 ms, and the model generated 18 tokens at 45.6 t/s. OMP returned the correct file contents in 518.62 seconds end to end with no second full prompt read.

## Final HTTP context checks

The separate API test used a repository archive with a release tag near the beginning. It sent a 16,384-token output request at both 400,000 and 409,344 input tokens. The server fitted the response budget to the remaining space and reported the full input counts. The branch omitted the previous assistant answers.

| Request | Prompt tokens | Reused | Prefill | Output tokens | Result |
|---|---:|---:|---:|---:|---|
| Cold archive | 400,000 | 0 | 530.46 s | 9 | Exact tag |
| Python follow-up | 400,041 | 400,008 | 0.55 s | 377 | Used the correct tag |
| Longer branch | 409,344 | 399,936 | 18.13 s | 9 | Exact tag |
| Oversized input | 409,715 | — | — | — | HTTP 400 with `context_length_exceeded` |

The cold read reached 754.1 input tokens/s. CPU-intensive builds started on this host near the end of that read. The 377-token follow-up generated at 12.3 t/s while the machine was busy. Generation rates for replies as short as nine tokens are especially sensitive to startup costs.

## Generating code with 400k inputs

The final `check.py --code` run varied the last instruction after the same repository archive. All three greedy responses stopped naturally within the 3,072-token limit and each contained one syntactically valid Python block. The test parses code without executing it. Generation includes reasoning. These are API calls without tool definitions.

| Task | Input tokens | Reused | Prefill | Generated tokens | Decode | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| Merge closed intervals | 400,039 | 399,975 | 492 ms | 215 | 42.87 t/s | 5.59 s |
| Count runs of ones | 400,054 | 399,975 | 469 ms | 1,035 | 43.85 t/s | 24.14 s |
| Bounded FIFO cache with tests | 400,037 | 399,975 | 388 ms | 2,670 | 45.46 t/s | 59.18 s |

Together the requests produced **3,920 tokens in 87.35 seconds of generation (44.88 t/s)**. They took 88.90 seconds including the HTTP request and input processing. The archive was already in cache.

An earlier attempt during parallel builds used a 1,536-token ceiling. Its three generations averaged 19.27 t/s. The last one hit the cap before finishing its tests. The two completed responses took 20.31 and 51.26 seconds to generate, versus 5.01 and 23.61 seconds when CPU pressure eased. The ceiling and machine load both changed, so these runs illustrate timing variability.

## OMP tool workflows

In a temporary workspace the client read the interval example and tests, corrected two comparison operators and wrote a status file. All three files matched the expected bytes. The four requests took 10.74 seconds of wall time. They produced 270 tokens in 4.78 seconds of generation (56.48 t/s). The first request processed all 3,677 prompt tokens. The next three needed 132, 64 and 11 new input tokens. Use `check-omp.sh --workflow` to repeat the task.

The write tool also copied a 1,926-byte JSON file and a 448-byte Python file exactly. The tool-call generations reached 94.3 and 81.5 t/s, respectively. These copy tasks benefit from matching the user's supplied text. The JSON call accepted 610 of 612 token proposals from lookup. The Python call accepted 196 of 208.
