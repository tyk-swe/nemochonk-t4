# Install NemoChonk T4

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

[Project overview](../../../README.md) · [Runtime settings](README.md) · [Measurements](RESULTS.md)

## Check the machine

The measured configuration uses **one Tesla T4, 32 vCPUs and 125 GiB of system RAM**. The engine builds for SM75 and the host's native CPU instruction set. Its CPU kernels target AVX-512 BW and VNNI. Use a dedicated directory on a filesystem with room for the 38.6 GB GGUF, the toolchain and a build. Model size and peak system memory use differ because the speed profile prepares an additional copy of expert data in RAM.

Use x86-64 Linux with a working NVIDIA driver, a CUDA toolkit with `nvcc` and cuBLAS, a compatible C++ compiler, CMake 3.24 or newer, Ninja, Git, curl, tmux and Python 3.11 or newer with venv support. For reference, the tested machine used CUDA 13.2, driver 595.112.13, GCC 15.2, CMake 4.3 and Python 3.12. [Oh My Pi](https://github.com/can1357/oh-my-pi) is optional for HTTP clients. Install its `omp` executable for the agent commands.

```sh
nvidia-smi
nvcc --version
lscpu
```

## Build the engine

The launcher expects `venv/`, `models/` and `run/` **beside** the Git checkout. Start from a fresh parent directory. Run the following commands in Bash and stay in the checkout for the remaining steps.

```sh
mkdir -p "$HOME/t4-maya"
cd "$HOME/t4-maya"
git clone https://github.com/tyk-swe/nemochonk-t4.git
cd nemochonk-t4
python3 -m venv ../venv
../venv/bin/python -m pip install -r tools/nemochonk/t4/requirements.txt
../venv/bin/python tools/nemochonk/t4/test_profile.py

export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
tools/nemochonk/t4/build.sh
```

The profile tests run without a GPU or model download. They check the OMP and engine settings, calibration files and model checksum handling.

If your toolkit lives elsewhere, set `CUDA_HOME` to its root and add its `bin` directory to `PATH` before building. Keep `CUDA_HOME` exported when starting the engine. The launcher defaults to `/usr/local/cuda`. If that directory is absent, it also recognizes a user installation under `~/llm/toolkit/cuda`. Set `JOBS=4` before the build command if compilation runs low on memory. The build also runs CPU tier and vision-prefix tests.

## Prepare Maya-S

Review the [model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). The following command downloads the single Maya-S GGUF from the [pinned upstream revision](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/tree/77b6990f864d6be50f7f81b60634a82dde1594b8/Maya-S) if missing. It checks the byte count and SHA-256 from [download.json](../download.json) and extracts the tokenizer and chat template. Rerun it to resume a partial download.

```sh
../venv/bin/python tools/nemochonk/t4/prepare.py --download
(cd tools/nemochonk/t4/profiles && sha256sum -c SHA256SUMS)
```

Already have the weights? Put the file or a symlink at `../models/NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf` and run `../venv/bin/python tools/nemochonk/t4/prepare.py` without `--download`. A mismatched model or tokenizer stops preparation. Keep other models in separate directories.

## Start the local API

The commands below create two symlinks without overwriting existing commands. Keep `$HOME/.local/bin` on your shell's search path. The launcher uses tmux to keep the server running across terminal disconnects.

```sh
mkdir -p "$HOME/.local/bin"
ln -s "$PWD/tools/nemochonk/t4/maya-t4" "$HOME/.local/bin/maya-t4"
ln -s "$PWD/tools/nemochonk/t4/maya-t4" "$HOME/.local/bin/omp-maya"
export PATH="$HOME/.local/bin:$PATH"
maya-t4 start
maya-t4 status
curl -fsS http://127.0.0.1:8082/v1/models
```

Look for `mistral-maya-s`, `409600` and `loaded`. The service binds only to `127.0.0.1:8082` and accepts unauthenticated requests from this host. Keep it on loopback. Use `maya-t4 logs` to inspect startup and `maya-t4 stop` to free device memory.

## Connect OMP

Register the `maya` entry from [models.yml](models.yml) in `~/.omp/agent/models.yml`. The sample's `local-maya` value is a local placeholder. If you already have providers, merge `maya` into the existing `providers` mapping. The following first-install command leaves any existing file in place.

```sh
mkdir -p "$HOME/.omp/agent"
if [ ! -e "$HOME/.omp/agent/models.yml" ]; then
  install -m 600 tools/nemochonk/t4/models.yml "$HOME/.omp/agent/models.yml"
else
  echo 'Merge the maya entry from tools/nemochonk/t4/models.yml into your existing providers.'
fi
```

Run `omp-maya` in a project directory. It uses the [local compaction settings](omp.yml), low reasoning effort and offline auxiliary services. It starts the server on demand after a reboot. For a running server, `omp --offline --model maya/mistral-maya-s --thinking low` uses your normal OMP configuration.

## Verify the installation

```sh
../venv/bin/python tools/nemochonk/t4/check.py
tools/nemochonk/t4/check-omp.sh --workflow
maya-t4 stats --last 4
```

The first command tests tool calling over HTTP. The second gives OMP temporary source files to read and edit, then verifies the exact file contents. To test 400,000 tokens, allow about ten minutes of exclusive server time per cold prompt. See [long-context checks and tuning](README.md#verify).

## Troubleshooting

| Symptom | What to check |
|---|---|
| CUDA out of memory | The measured server used about 14.3 GiB of VRAM. Check `nvidia-smi` for other jobs. Lower `--expert-cache` in [configure.py](configure.py) if necessary. |
| Excessive system memory use | Set `MAYA_NC_IQ_PREFILL_PACK` to `0` in [configure.py](configure.py). This gives up roughly 32 GiB of extra packing and can slow prompt processing. |
| Long pauses during generation | Inspect `maya-t4 stats` and compare when parallel builds have finished. CPU offload depends on available CPU and memory bandwidth. |
| Unknown OMP model | Confirm the `maya` entry is under `providers` and that `omp` is on `PATH`. Check `maya-t4 status`. |
| Incorrect CPU placement | Review `MAYA_NC_CPU_LANE_CPUS` and `--cpu-threads` for the actual topology. The benchmark used even-numbered vCPUs first and 30 workers. |

Run `maya-t4 restart` after changing the configuration. Restarting clears the in-memory conversation cache.
