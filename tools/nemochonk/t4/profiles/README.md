# OMP calibration files

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

The [T4 configuration](../configure.py) loads these read-only defaults. To supply a local replacement, put a file of the same name in the model directory beside the GGUF. Run `sha256sum -c SHA256SUMS` here to verify the bundled files.

| File | Format | Purpose |
|---|---|---|
| `omp.eprof` | `NCEPROF1`, three little-endian 32-bit counts (40, 512, 1), then 41 × 512 unsigned 64-bit counts | Rank experts for placement in the 4,900 MiB device cache |
| `omp-draft.bin` | 12,288 unique little-endian 32-bit vocabulary IDs | Choose the output rows evaluated by the MTP drafter |

The expert counters summarize routing over calibration requests. The draft list starts with IDs 0–255 and then ranks recurring tokens from generated coding examples by frequency. Only tokens observed in at least three examples qualify for that portion. The remaining entries follow the [bundled vocabulary order](../../../../data/draft-vocab-nemochonk.bin), skipping duplicates. The last 2,048 positions can adapt during generation. The verifier always sees the full vocabulary.

These files contain aggregate counts and individual token IDs. They contain no GGUF tensors, input strings, chat logs or saved conversation state. The [measurements](../RESULTS.md#choosing-the-local-omp-profile) include results with the original vocabulary and alternate placements.
