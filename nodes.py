import json
import os
import urllib.error
import urllib.request

import folder_paths

from . import hf_download, server_manager
from .utils import batch_to_data_uris

GEMMA4_SUBDIR = "gemma4_gguf"

# Default source repo/filenames for HauhauCS/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP.
# Used to auto-download missing weights straight into models/gemma4_gguf/.
DEFAULT_REPO_ID = "HauhauCS/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP"
DEFAULT_MODEL_FILENAME = "Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
DEFAULT_MMPROJ_FILENAME = "mmproj-Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf"
DEFAULT_MTP_FILENAME = "mtp-gemma-4-31B-it.gguf"


def _model_dir():
    base = os.path.join(folder_paths.models_dir, GEMMA4_SUBDIR)
    os.makedirs(base, exist_ok=True)
    return base


def _resolve_weight(repo_id, filename, auto_download):
    """Resolve `filename` to a local path under models/gemma4_gguf/, downloading
    it from `repo_id` first if it's missing and auto_download is enabled.
    Returns None if filename is empty/"none" (feature disabled).
    """
    filename = (filename or "").strip()
    if not filename or filename.lower() == "none":
        return None

    base = _model_dir()
    local_path = os.path.join(base, filename)

    if os.path.isfile(local_path):
        return local_path

    if not auto_download:
        raise FileNotFoundError(
            f"[Gemma4] File not found: {local_path}\n"
            f"Either place it there manually, or enable 'auto_download' to fetch "
            f"'{filename}' from '{repo_id}' automatically."
        )

    return hf_download.ensure_file(repo_id=repo_id, filename=filename, local_dir=base)


class Gemma4ServerLoader:
    """Starts (or reuses) a persistent llama-server instance for a Gemma-4 GGUF model
    (default: HauhauCS/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP).

    As long as the configuration below doesn't change between runs, the underlying
    llama-server process and its resident model weights are reused across workflow
    executions, so consecutive requests pay no reload cost. Change any setting (or
    toggle keep_loaded off) to force a clean restart.

    If a weight file isn't found under <ComfyUI>/models/gemma4_gguf/, it is
    downloaded automatically from `repo_id` (when auto_download is enabled) and
    saved there for future runs. Leave mmproj_filename/mtp_filename blank (or
    "none") to disable vision input / MTP speculative decoding respectively.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "repo_id": ("STRING", {"default": DEFAULT_REPO_ID}),
                "model_filename": ("STRING", {"default": DEFAULT_MODEL_FILENAME}),
                "mmproj_filename": ("STRING", {"default": DEFAULT_MMPROJ_FILENAME}),
                "mtp_filename": ("STRING", {"default": DEFAULT_MTP_FILENAME}),
                "auto_download": ("BOOLEAN", {"default": True}),
                "llama_server_path": ("STRING", {"default": "llama-server"}),
                "n_gpu_layers": ("INT", {"default": 99, "min": -1, "max": 999}),
                "n_ctx": ("INT", {"default": 8192, "min": 512, "max": 262144, "step": 512}),
                "n_batch": ("INT", {"default": 2048, "min": 64, "max": 8192, "step": 64}),
                "n_ubatch": ("INT", {"default": 512, "min": 32, "max": 4096, "step": 32}),
                "flash_attn": ("BOOLEAN", {"default": True}),
                "cache_type_k": (["f16", "q8_0", "q4_0"], {"default": "q8_0"}),
                "cache_type_v": (["f16", "q8_0", "q4_0"], {"default": "q8_0"}),
                "host": ("STRING", {"default": "127.0.0.1"}),
                "port": ("INT", {"default": 0, "min": 0, "max": 65535}),
                "keep_loaded": ("BOOLEAN", {"default": True}),
                "startup_timeout": ("INT", {"default": 180, "min": 10, "max": 900}),
            },
            "optional": {
                "extra_args": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("GEMMA4_SERVER",)
    RETURN_NAMES = ("server",)
    FUNCTION = "load"
    CATEGORY = "Gemma4"

    def load(
        self,
        repo_id,
        model_filename,
        mmproj_filename,
        mtp_filename,
        auto_download,
        llama_server_path,
        n_gpu_layers,
        n_ctx,
        n_batch,
        n_ubatch,
        flash_attn,
        cache_type_k,
        cache_type_v,
        host,
        port,
        keep_loaded,
        startup_timeout,
        extra_args="",
    ):
        model_path = _resolve_weight(repo_id, model_filename, auto_download)
        if model_path is None:
            raise ValueError("[Gemma4] model_filename is required.")
        mmproj_path = _resolve_weight(repo_id, mmproj_filename, auto_download)
        mtp_path = _resolve_weight(repo_id, mtp_filename, auto_download)

        base_url = server_manager.ensure_server(
            llama_server_path=llama_server_path,
            model_path=model_path,
            mmproj_path=mmproj_path,
            mtp_path=mtp_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_ubatch=n_ubatch,
            flash_attn=flash_attn,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            host=host,
            port=port,
            extra_args=extra_args,
            keep_loaded=keep_loaded,
            startup_timeout=startup_timeout,
        )
        return ({"base_url": base_url},)


class Gemma4VisionChat:
    """Sends an (optional) image plus a text prompt to the persistent Gemma-4 server
    and returns the generated text, e.g. 'Describe this image.' or
    'Count the number of people in this image.'

    Connect the `text` output to a Show/Preview Text node to view the result.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server": ("GEMMA4_SERVER",),
                "prompt": ("STRING", {"multiline": True, "default": "Describe this image."}),
                "max_tokens": ("INT", {"default": 512, "min": 1, "max": 8192}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 500}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.1, "min": 0.0, "max": 3.0, "step": 0.01}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2 ** 31 - 1}),
            },
            "optional": {
                "image": ("IMAGE",),
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate"
    CATEGORY = "Gemma4"

    def generate(
        self,
        server,
        prompt,
        max_tokens,
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        seed,
        image=None,
        system_prompt="",
    ):
        base_url = server["base_url"]

        content = []
        if image is not None:
            for data_uri in batch_to_data_uris(image):
                content.append({"type": "image_url", "image_url": {"url": data_uri}})
        content.append({"type": "text", "text": prompt})

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "stream": False,
        }
        if seed is not None and seed >= 0:
            payload["seed"] = seed

        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"[Gemma4] llama-server returned an error ({exc.code}): {err_body}")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"[Gemma4] Could not reach llama-server at {base_url}: {exc}. "
                f"Make sure the Gemma4ServerLoader node ran successfully first."
            )

        text = result["choices"][0]["message"]["content"]
        return (text,)


class Gemma4UnloadModel:
    """Explicitly stops the persistent llama-server process to free VRAM/RAM.

    Wire the `trigger` input (e.g. from Gemma4VisionChat's text output) if you want
    this to run only after generation has finished, rather than in parallel.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server": ("GEMMA4_SERVER",),
            },
            "optional": {
                "trigger": ("*", {}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "unload"
    CATEGORY = "Gemma4"
    OUTPUT_NODE = True

    def unload(self, server, trigger=None):
        was_running = server_manager.is_running()
        server_manager.stop_server()
        status = "Gemma4 llama-server stopped." if was_running else "Gemma4 llama-server was not running."
        print(f"[Gemma4] {status}")
        return (status,)


NODE_CLASS_MAPPINGS = {
    "Gemma4ServerLoader": Gemma4ServerLoader,
    "Gemma4VisionChat": Gemma4VisionChat,
    "Gemma4UnloadModel": Gemma4UnloadModel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Gemma4ServerLoader": "Gemma4 Server Loader (llama.cpp)",
    "Gemma4VisionChat": "Gemma4 Vision Chat",
    "Gemma4UnloadModel": "Gemma4 Unload Model",
}
