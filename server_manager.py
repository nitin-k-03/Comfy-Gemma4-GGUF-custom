"""Process lifecycle management for a persistent llama-server instance.

The whole point of this module is to make "keep the model loaded in memory"
essentially free: as long as the requested configuration (model path, mmproj,
mtp draft head, context size, GPU layers, ...) doesn't change between node
executions, `ensure_server` returns almost instantly by reusing the already
running process instead of relaunching llama-server and reloading ~20GB of
weights from disk.

Only a single llama-server instance is kept resident at a time (this targets
the common single-GPU workflow). If the configuration changes, the old
process is cleanly stopped and a new one is started in its place.
"""

import atexit
import hashlib
import json
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

_lock = threading.Lock()
_current = {"process": None, "signature": None, "base_url": None, "log_thread": None}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_signature(args_dict) -> str:
    payload = json.dumps(args_dict, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stream_log(pipe, prefix):
    try:
        for line in iter(pipe.readline, b""):
            if not line:
                break
            print(f"[{prefix}] {line.decode('utf-8', errors='replace').rstrip()}")
    except Exception:
        pass


def _health_check(base_url: str, timeout_s: int = 180) -> bool:
    deadline = time.time() + timeout_s
    url = f"{base_url}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _terminate(proc, timeout=15):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
    except Exception as exc:
        print(f"[Gemma4] Error stopping llama-server process: {exc}")


def stop_server():
    """Explicitly stop the resident llama-server, if any."""
    with _lock:
        _terminate(_current.get("process"))
        _current["process"] = None
        _current["signature"] = None
        _current["base_url"] = None


atexit.register(stop_server)


def is_running() -> bool:
    proc = _current.get("process")
    return proc is not None and proc.poll() is None


def current_base_url():
    return _current.get("base_url")


def ensure_server(
    llama_server_path,
    model_path,
    mmproj_path,
    mtp_path,
    n_gpu_layers,
    n_ctx,
    n_batch,
    n_ubatch,
    flash_attn,
    cache_type_k,
    cache_type_v,
    host,
    port,
    extra_args,
    keep_loaded,
    startup_timeout,
) -> str:
    """Start (or reuse) a persistent llama-server process matching the given
    configuration. Returns the base URL (e.g. http://127.0.0.1:8080).
    """
    sig_payload = {
        "llama_server_path": llama_server_path,
        "model_path": model_path,
        "mmproj_path": mmproj_path,
        "mtp_path": mtp_path,
        "n_gpu_layers": n_gpu_layers,
        "n_ctx": n_ctx,
        "n_batch": n_batch,
        "n_ubatch": n_ubatch,
        "flash_attn": flash_attn,
        "cache_type_k": cache_type_k,
        "cache_type_v": cache_type_v,
        "host": host,
        "port": port,
        "extra_args": extra_args,
    }
    signature = _make_signature(sig_payload)

    with _lock:
        proc = _current.get("process")

        # Fast path: identical config already running -> reuse instantly, no reload.
        if keep_loaded and proc is not None and proc.poll() is None and _current.get("signature") == signature:
            return _current["base_url"]

        # Config changed (or keep_loaded is False): stop whatever is running first.
        if proc is not None and proc.poll() is None:
            print("[Gemma4] Configuration changed (or reload requested) - restarting llama-server...")
            _terminate(proc)

        actual_port = port if port and port > 0 else _find_free_port()
        base_url = f"http://{host}:{actual_port}"

        cmd = [
            llama_server_path,
            "-m", model_path,
            "--host", host,
            "--port", str(actual_port),
            "-ngl", str(n_gpu_layers),
            "-c", str(n_ctx),
        ]
        if mmproj_path:
            cmd += ["--mmproj", mmproj_path]
        if mtp_path:
            cmd += ["-md", mtp_path, "--spec-type", "draft-mtp"]
        if flash_attn:
            cmd += ["-fa", "on"]
        if n_batch:
            cmd += ["-b", str(n_batch)]
        if n_ubatch:
            cmd += ["-ub", str(n_ubatch)]
        if cache_type_k and cache_type_k != "f16":
            cmd += ["--cache-type-k", cache_type_k]
        if cache_type_v and cache_type_v != "f16":
            cmd += ["--cache-type-v", cache_type_v]
        if extra_args:
            cmd += extra_args.split()

        print("[Gemma4] Launching llama-server:")
        print("  " + " ".join(cmd))

        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"[Gemma4] Could not launch '{llama_server_path}'. Make sure llama.cpp's "
                f"llama-server binary is installed and either on PATH or pointed to via "
                f"the 'llama_server_path' input. Original error: {exc}"
            )

        log_thread = threading.Thread(target=_stream_log, args=(proc.stdout, "llama-server"), daemon=True)
        log_thread.start()

        _current["process"] = proc
        _current["signature"] = signature
        _current["base_url"] = base_url
        _current["log_thread"] = log_thread

    ok = _health_check(base_url, timeout_s=startup_timeout)
    if not ok:
        raise RuntimeError(
            f"[Gemma4] llama-server did not become healthy within {startup_timeout}s. "
            f"Check the ComfyUI console output above for the actual llama-server error "
            f"(common causes: wrong model/mmproj path, out-of-memory, unsupported flag)."
        )

    print(f"[Gemma4] llama-server ready at {base_url}")
    return base_url
