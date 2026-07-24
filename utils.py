"""Small helpers for converting ComfyUI IMAGE tensors into data URIs
that can be sent to a llama.cpp / llama-server multimodal chat endpoint.
"""

import base64
import io

import numpy as np
from PIL import Image


def tensor_to_data_uri(image_tensor) -> str:
    """Convert a single HWC float tensor (0-1 range) into a base64 PNG data URI."""
    arr = image_tensor.detach().cpu().numpy() if hasattr(image_tensor, "detach") else np.asarray(image_tensor)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        img = Image.fromarray(arr, mode="L")
    elif arr.shape[-1] == 1:
        img = Image.fromarray(arr[..., 0], mode="L")
    elif arr.shape[-1] == 4:
        img = Image.fromarray(arr, mode="RGBA")
    else:
        img = Image.fromarray(arr, mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def batch_to_data_uris(image_batch):
    """image_batch: ComfyUI IMAGE tensor of shape [B, H, W, C]. Returns a list of data URIs,
    one per image in the batch, in order.
    """
    return [tensor_to_data_uri(image_batch[i]) for i in range(image_batch.shape[0])]
