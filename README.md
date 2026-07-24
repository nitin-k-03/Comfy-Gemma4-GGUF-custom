# ComfyUI Gemma4 Vision Node

## This is entirely AI generated

Custom ComfyUI nodes for running the
[HauhauCS/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP](https://huggingface.co/HauhauCS/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP)
GGUF model (or any other `gemma4` GGUF release with an `mmproj` file) as an
image-to-text / VQA node: feed it an image and a prompt ("describe this
image", "count the people in this image", ...) and get a text output you can
wire into any Show/Preview Text node.

## Why a server, not an embedded model?

Rather than embedding `llama-cpp-python` inside ComfyUI's own process, this
node launches (and keeps alive) a standalone `llama-server` process from
[llama.cpp](https://github.com/ggml-org/llama.cpp) and talks to it over HTTP.
This has three advantages for this specific model:

- The **MTP speculative-decoding speedup (~53% faster, lossless)** shipped
  with this model release is only validated through `llama-server` /
  `llama-cli`, not through Python bindings.
- The model (and its VRAM) stays resident **independently of ComfyUI's own
  process**, so a ComfyUI reload/crash doesn't force a ~20GB reload.
- No compiled Python extension to install — just a prebuilt `llama-server`
  binary.

The `Gemma4ServerLoader` node reuses the already-running server whenever its
settings haven't changed, so repeated generations are effectively free of
load time. It only restarts the process if you change a setting (model path,
context size, GPU layers, etc.) or explicitly disable `keep_loaded`.

## 1. Install llama.cpp

Download a recent `llama-server` build from the
[llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases)
(CUDA/ROCm/Vulkan build matching your GPU), recent enough to support the
`gemma4` architecture and its multimodal (`mmproj`) vision pipeline. Either:

- put `llama-server` (or `llama-server.exe`) on your `PATH`, or
- point the `llama_server_path` input at the full path to the binary.

## 2. Model files

The `Gemma4 Server Loader` node checks `<ComfyUI>/models/gemma4_gguf/` for the
required GGUF files on every run, and **downloads any that are missing
straight from Hugging Face** (via `huggingface_hub`), saving them into that
folder for all future runs:

```
<ComfyUI>/models/gemma4_gguf/
├── Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf   # main model
├── mmproj-Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf  # vision projector
└── mtp-gemma-4-31B-it.gguf                                    # optional speculative draft head
```

You can also place the files there yourself ahead of time (e.g. on a
persistent volume) — the node only downloads what's missing. Set
`auto_download` to `False` on the loader node to disable automatic
downloads entirely and require the files to already be present.

Some Gemma releases are gated on Hugging Face and require accepting the
license on the model page plus a Hugging Face token available as the
`HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) environment variable for downloads
to succeed.

## 3. Install this node pack

```bash
cd ComfyUI/custom_nodes
# copy/clone this folder here as "gemma_4_gguf" if it isn't already
pip install -r gemma_4_gguf/requirements.txt
```

Restart ComfyUI.

## 4. Nodes

### Gemma4 Server Loader (llama.cpp)
Starts/reuses the persistent `llama-server` process.

| Input | Notes |
|---|---|
| `repo_id` | Hugging Face repo to auto-download missing files from |
| `model_filename` | Main text/decoder GGUF (Q4_K_M) |
| `mmproj_filename` | Vision projector GGUF — required for image input. Leave blank/"none" to disable vision |
| `mtp_filename` | Optional MTP draft head — enables ~53% faster speculative decoding. Leave blank/"none" to disable |
| `auto_download` | Download missing files from `repo_id` into `models/gemma4_gguf/` automatically |
| `llama_server_path` | Binary path, default `llama-server` (assumes it's on PATH) |
| `n_gpu_layers` | `-1`/`99` = offload everything to GPU |
| `n_ctx` | Context window. Model supports up to 256K, but 4K–16K is plenty for captioning/VQA and saves a lot of VRAM |
| `n_batch` / `n_ubatch` | Prompt processing batch sizes |
| `flash_attn` | Enable flash attention (recommended on) |
| `cache_type_k` / `cache_type_v` | Quantize the KV cache (`q8_0` recommended) to fit more context in less VRAM |
| `keep_loaded` | Reuse the running server across executions when settings match (leave on) |
| `startup_timeout` | Seconds to wait for the model to finish loading on (re)start |
| `extra_args` | Any extra raw `llama-server` flags |

Output: `server` (`GEMMA4_SERVER`) → feed into `Gemma4 Vision Chat`.

### Gemma4 Vision Chat
| Input | Notes |
|---|---|
| `server` | From the loader node |
| `image` | Optional. ComfyUI `IMAGE` (supports batches — multiple images per request) |
| `prompt` | e.g. "Describe this image.", "Count the number of people in this image." |
| `system_prompt` | Optional system message |
| `temperature`/`top_k`/`top_p`/`min_p`/`repeat_penalty` | Default to the values recommended on the model card |

Output: `text` (`STRING`) → wire into any Show/Preview Text node.

### Gemma4 Unload Model
Explicitly stops the `llama-server` process to free VRAM/RAM when you're
done. Optionally connect its `trigger` input to the chat node's output to
force ordering ("unload only after generation finishes").

## Example graph

```
Load Image ─┐
             ├──> Gemma4 Vision Chat ──> Show Text
   prompt ───┘          ▲
                         │
Gemma4 Server Loader ────┘
```

## Notes & tuning

- Weights total ≈ 20.2 GB (18.7 GB model + 1.2 GB mmproj + 0.28 GB MTP head).
  Comfortable full-GPU operation wants a 24GB-class GPU; reduce `n_gpu_layers`
  for partial CPU offload on smaller GPUs.
- The model card recommends avoiding multi-GPU *tensor-split* mode for this
  model; prefer a single GPU or layer-split/priority-order if you must span
  GPUs.
- If you query the same image with several different prompts back-to-back,
  llama.cpp's prompt/slot caching can avoid re-encoding the image each time —
  see `--slot-save-path` and related flags via `extra_args` if you want to
  push this further.
