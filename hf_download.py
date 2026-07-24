"""Helpers for ensuring Gemma4 GGUF weight files are present locally,
downloading them from Hugging Face straight into the correct ComfyUI models
subfolder if they're missing.
"""

import os


def ensure_file(repo_id: str, filename: str, local_dir: str) -> str:
    """Return the local path to `filename` from `repo_id`, downloading it into
    `local_dir` (creating it if necessary) if it isn't already present there.
    """
    os.makedirs(local_dir, exist_ok=True)
    dest = os.path.join(local_dir, filename)

    if os.path.isfile(dest):
        return dest

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "[Gemma4] huggingface_hub is required to auto-download model weights. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    print(f"[Gemma4] '{filename}' not found in {local_dir} - downloading from {repo_id} ...")
    downloaded_path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)
    print(f"[Gemma4] Download complete: {downloaded_path}")
    return downloaded_path
