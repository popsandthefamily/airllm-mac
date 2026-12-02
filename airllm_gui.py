"""AirLLM for Mac: a native-feeling chat app and Hugging Face model browser for AirLLM.

Install with scripts/install.sh, then open AirLLM from ~/Applications.
Run directly:  <venv>/bin/python airllm_gui.py   (AIRLLM_GUI_DEBUG=1 enables the web inspector)
"""
import gc
import json
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import markdown
import nh3
import webview
from huggingface_hub import (HfApi, get_token, hf_hub_download, login, logout,
                             scan_cache_dir, snapshot_download)
from huggingface_hub.constants import HF_HUB_CACHE
from tqdm import tqdm as _vanilla_tqdm

APP_DIR = Path(__file__).resolve().parent
UI_INDEX = APP_DIR / "ui" / "index.html"
ICON = APP_DIR / "assets" / "AppIcon.icns"
SUPPORT_DIR = Path.home() / "Library/Application Support/AirLLM"
SETTINGS_FILE = SUPPORT_DIR / "settings.json"
LOG_FILE = Path.home() / "Library/Logs/AirLLM-GUI.log"
APP_VERSION = "0.1.0"

DEFAULTS = {
    "max_new_tokens": 200,
    "context_tokens": 1024,
    "system_prompt": "",
    "send_key": "enter",            # "enter" or "cmd-enter"
    "appearance": "system",         # "system" | "light" | "dark"
    "reduce_transparency": False,
    "limit_downloads": False,       # optional per-user cap on model download size
    "size_limit_gb": 15,            # the cap, used only when limit_downloads is on
    "autoload_last": True,
    "last_model": None,
    "local_models": [],
}

DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
               "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}

api_hf = HfApi()


# ----------------------------------------------------------------- settings
def load_settings():
    s = dict(DEFAULTS)
    try:
        saved = json.loads(SETTINGS_FILE.read_text())
        # settings from before the limit became optional: keep their limit switched on
        if "size_limit_gb" in saved and "limit_downloads" not in saved:
            saved["limit_downloads"] = True
        s.update(saved)
    except Exception:
        pass
    return clean_settings(s)


def clean_settings(s):
    def clamp(v, lo, hi, default):
        try:
            return max(lo, min(hi, int(v)))
        except Exception:
            return default
    out = dict(DEFAULTS)
    out.update({k: s[k] for k in DEFAULTS if k in s})
    out["max_new_tokens"] = clamp(out["max_new_tokens"], 1, 2048, 200)
    out["context_tokens"] = clamp(out["context_tokens"], 128, 4096, 1024)
    out["size_limit_gb"] = clamp(out["size_limit_gb"], 1, 100_000, 15)
    out["limit_downloads"] = bool(out["limit_downloads"])
    out["send_key"] = out["send_key"] if out["send_key"] in ("enter", "cmd-enter") else "enter"
    out["appearance"] = out["appearance"] if out["appearance"] in ("system", "light", "dark") else "system"
    out["reduce_transparency"] = bool(out["reduce_transparency"])
    out["autoload_last"] = bool(out["autoload_last"])
    out["system_prompt"] = str(out["system_prompt"])[:4000]
    out["local_models"] = [str(p) for p in out["local_models"] if isinstance(p, str)]
    return out


def save_settings(s):
    SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(s, indent=2))


# ------------------------------------------------------- model compatibility
def check_compat(cfg):
    """(status, reason) for AirLLM's Mac (MLX) engine. status: yes | maybe | no."""
    if "auto_map" in cfg:
        return "no", "Custom Transformers code is not supported."
    arch = (cfg.get("architectures") or [""])[0]
    if arch not in ("LlamaForCausalLM", "MistralForCausalLM"):
        return "no", f"{arch or 'This'} architecture isn't supported by AirLLM on Mac (Llama only)."
    if cfg.get("quantization_config"):
        return "no", "Pre-quantized weights (GPTQ/AWQ/bitsandbytes) can't be loaded."
    if cfg.get("tie_word_embeddings"):
        return "no", "Uses tied embeddings, which AirLLM's Mac engine can't load."
    theta = cfg.get("rope_theta", 10000)
    if theta not in (10000, 10000.0, None):
        return "no", (f"Uses rope_theta={theta:g}. AirLLM's Mac engine assumes 10000, "
                      "so replies would be garbage (affects Llama 3 and CodeLlama).")
    if cfg.get("rope_scaling"):
        return "no", "Uses RoPE scaling, which AirLLM's Mac engine ignores."
    if arch == "MistralForCausalLM":
        return "maybe", "Mistral shares Llama's layout and may work, but it's untested."
    return "yes", "Llama architecture with standard settings. Should work."


def estimate_bytes(safetensors_info):
    if not safetensors_info or not getattr(safetensors_info, "parameters", None):
        return None
    return sum(n * DTYPE_BYTES.get(dt, 2) for dt, n in safetensors_info.parameters.items())


def select_files(siblings):
    """Files AirLLM needs: root configs/tokenizer + one weight format."""
    root = [s for s in siblings if "/" not in s.rfilename]
    st = [s for s in root if s.rfilename.endswith(".safetensors")
          and not s.rfilename.startswith("consolidated")]
    weights = st
    aux = [s for s in root if s.rfilename.endswith((".json", ".model", ".txt", ".tiktoken"))
           and not (st and s.rfilename == "pytorch_model.bin.index.json")]
    return weights, aux


def render_markdown(md_text, repo):
    md_text = re.sub(r"\A---\n.*?\n---\n", "", md_text[:200_000], flags=re.S)
    raw = markdown.markdown(md_text, extensions=["fenced_code", "tables", "sane_lists"])

    def attr_filter(tag, attr, value):
        if attr not in ("src", "href"):
            return value
        v = value.strip()
        if v.startswith(("https://", "http://")):
            return v
        if v.startswith("#"):
            return v if attr == "href" else None
        if ":" in v.split("/")[0]:      # data:, javascript:, etc.
            return None
        kind = "resolve" if attr == "src" else "blob"
        return f"https://huggingface.co/{repo}/{kind}/main/{v.lstrip('./')}"

    return nh3.clean(raw, attribute_filter=attr_filter, url_schemes={"http", "https"},
                     tags=nh3.ALLOWED_TAGS - {"img"},
                     link_rel="noopener noreferrer")


# ------------------------------------------------------------ local storage
def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def model_complete(snap):
    snap = Path(snap)
    if not (snap / "config.json").exists():
        return False
    for idx in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if (snap / idx).exists():
            try:
                files = set(json.loads((snap / idx).read_text())["weight_map"].values())
                return all((snap / f).exists() for f in files)
            except Exception:
                return False
    return (snap / "model.safetensors").exists() or (snap / "pytorch_model.bin").exists()


def validate_model_for_loading(path):
    path = Path(path)
    for name in ("config.json", "tokenizer_config.json"):
        config_path = path / name
        if name == "tokenizer_config.json" and not config_path.exists():
            continue
        config = json.loads(config_path.read_text())
        if not isinstance(config, dict) or "auto_map" in config:
            raise ValueError(f"{name} must not declare custom Transformers code.")

    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("The Safetensors index has no weights.")
        for name in set(weight_map.values()):
            if (not isinstance(name, str) or Path(name).name != name
                    or not name.endswith(".safetensors") or not (path / name).is_file()):
                raise ValueError("The Safetensors index must reference existing Safetensors files in the model directory.")
    elif not (path / "model.safetensors").is_file():
        raise ValueError("Only Safetensors model weights are supported.")
    if any(path.glob("pytorch_model*.bin*")):
        raise ValueError("Remove legacy PyTorch checkpoint files before loading this model.")


def read_arch(snap):
    try:
        cfg = json.loads((Path(snap) / "config.json").read_text())
        return check_compat(cfg)
    except Exception:
        return "no", "Couldn't read config.json."


def installed_models(local_paths):
    out = []
    try:
        cache = scan_cache_dir()
        repos = [r for r in cache.repos if r.repo_type == "model"]
    except Exception:
        repos = []
    for repo in repos:
        for rev in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True):
            if model_complete(rev.snapshot_path):
                status, reason = read_arch(rev.snapshot_path)
                out.append({"id": repo.repo_id, "path": str(rev.snapshot_path),
                            "size": dir_size(repo.repo_path), "kind": "hub",
                            "prepared": (Path(rev.snapshot_path) / "splitted_model").exists(),
                            "compat": status, "reason": reason})
                break
    for p in local_paths:
        if Path(p).is_dir():
            status, reason = read_arch(p)
            out.append({"id": Path(p).name, "path": p, "size": dir_size(p), "kind": "local",
                        "prepared": (Path(p) / "splitted_model").exists(),
                        "compat": status, "reason": reason,
                        "complete": model_complete(p)})
    out.sort(key=lambda m: m["id"].lower())
    return out


def find_installed(model_id, local_paths):
    return next((m for m in installed_models(local_paths)
                 if m["id"] == model_id or m["path"] == model_id), None)


# ------------------------------------------------------------------ prompts
def format_prompt(tok, msgs, system):
    full = ([{"role": "system", "content": system}] if system else []) + msgs
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
        except Exception:
            if system and msgs:   # template without a system role: fold it in
                merged = [dict(msgs[0], content=f"{system}\n\n{msgs[0]['content']}")] + msgs[1:]
                return tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
            raise
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in full]
    return "\n".join(lines) + "\nAssistant:"


def build_input_ids(tok, msgs, system, max_tokens):
    msgs = list(msgs)
    while True:
        prompt = format_prompt(tok, msgs, system)
        has_bos = bool(tok.bos_token) and prompt.startswith(tok.bos_token)
        ids = tok([prompt], return_tensors="np", return_attention_mask=False,
                  add_special_tokens=not has_bos)["input_ids"]
        if ids.shape[1] <= max_tokens:
            return ids
        if len(msgs) <= 1:
            return ids[:, -max_tokens:]
        msgs = msgs[2:]


# ------------------------------------------------------------------- engine
class Engine:
    def __init__(self, emit):
        self.emit = emit
        self.model = None
        self.model_id = None
        self.state = "idle"          # idle | loading | ready | generating
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._airllm = None

    def _import(self):
        if self._airllm is None:
            import mlx.core  # noqa: F401
            import airllm
            import airllm.airllm_llama_mlx as mm
            mm.tqdm = lambda it, *a, **k: it   # silence per-token layer bars
            self._airllm = airllm
        return self._airllm

    def warm_up(self):
        try:
            self._import()
        except Exception:
            traceback.print_exc()

    def load(self, model_id, path):
        with self.lock:
            self.state = "loading"
            self.emit({"type": "engine", "state": "loading", "model": model_id})
            try:
                validate_model_for_loading(path)
                airllm = self._import()
                self.model, self.model_id = None, None
                gc.collect()
                self.model = airllm.AutoModel.from_pretrained(str(path))
                self.model_id = model_id
                self.state = "ready"
                self.emit({"type": "engine", "state": "ready", "model": model_id})
                return True
            except Exception as e:
                traceback.print_exc()
                self.model, self.model_id, self.state = None, None, "idle"
                self.emit({"type": "engine", "state": "idle", "model": None})
                self.emit({"type": "error", "title": "Couldn't load the model", "message": str(e)})
                return False

    def unload(self):
        with self.lock:
            self.model, self.model_id, self.state = None, None, "idle"
            gc.collect()
            self.emit({"type": "engine", "state": "idle", "model": None})

    def generate(self, msgs, settings):
        with self.lock:
            if self.model is None:
                self.emit({"type": "gen_error", "message": "No model is loaded."})
                return
            self.state = "generating"
            self.stop_event.clear()
            self.emit({"type": "engine", "state": "generating", "model": self.model_id})
            try:
                import mlx.core as mx
                tok = self.model.tokenizer
                ids = build_input_ids(tok, msgs, settings["system_prompt"].strip(),
                                      settings["context_tokens"])
                limit = settings["max_new_tokens"]
                out, t0, first = [], time.time(), None
                for t in self.model.model_generate(mx.array(ids)):
                    tid = t.item()
                    first = first or time.time()
                    if tid == tok.eos_token_id:
                        break
                    out.append(tid)
                    self.emit({"type": "partial", "text": tok.decode(out, skip_special_tokens=True),
                               "tokens": len(out), "limit": limit})
                    if len(out) >= limit or self.stop_event.is_set():
                        break
                elapsed = time.time() - (first or t0)
                self.emit({"type": "gen_done", "tokens": len(out),
                           "seconds": round(time.time() - t0, 1),
                           "tps": round(len(out) / elapsed, 2) if elapsed > 0 and out else 0,
                           "stopped": self.stop_event.is_set()})
            except Exception as e:
                traceback.print_exc()
                self.emit({"type": "gen_error", "message": str(e)})
            finally:
                self.state = "ready" if self.model is not None else "idle"
                self.emit({"type": "engine", "state": self.state, "model": self.model_id})


# --------------------------------------------------------------- downloads
class DownloadCancelled(Exception):
    pass


class Downloader:
    def __init__(self, emit):
        self.emit = emit
        self.active = None
        self.cancel = threading.Event()

    def start(self, repo, limit_gb):
        if self.active:
            return {"ok": False, "error": f"Already downloading {self.active}."}
        self.active = repo
        self.cancel.clear()
        threading.Thread(target=self._run, args=(repo, limit_gb), daemon=True).start()
        return {"ok": True}

    def _run(self, repo, limit_gb):
        token = get_token()
        try:
            self.emit({"type": "dl", "repo": repo, "phase": "checking"})
            info = api_hf.model_info(repo, files_metadata=True, token=token)
            weights, aux = select_files(info.siblings or [])
            if not weights:
                raise RuntimeError("No Safetensors weights found in this repo.")
            total = sum((s.size or 0) for s in weights + aux)
            if limit_gb and total > limit_gb * 1e9:
                raise RuntimeError(f"This model is {total / 1e9:.1f} GB, over your "
                                   f"{limit_gb} GB download limit.")
            free = shutil.disk_usage(Path(HF_HUB_CACHE).parent if not Path(HF_HUB_CACHE).exists()
                                     else HF_HUB_CACHE).free
            if free < total * 2.1:
                raise RuntimeError(f"Not enough disk space: need about {total * 2.1 / 1e9:.1f} GB "
                                   f"(download + prepared layers), {free / 1e9:.1f} GB free.")
            patterns = [s.rfilename for s in weights + aux]
            plan = snapshot_download(repo, revision=info.sha, allow_patterns=patterns, token=token, dry_run=True)
            need = sum((f.file_size or 0) for f in plan if f.will_download) or 1

            counts, last = {}, [0.0]
            dl, started = self, time.time()

            class ProgressTqdm(_vanilla_tqdm):
                def __init__(self, *a, **k):
                    k.pop("name", None)
                    k["file"] = open(os.devnull, "w")
                    super().__init__(*a, **k)

                def update(self, n=1):
                    if dl.cancel.is_set():
                        raise DownloadCancelled()
                    if n and getattr(self, "unit", "") == "B":
                        counts[id(self)] = counts.get(id(self), 0) + n
                        now = time.time()
                        if now - last[0] > 0.25:
                            last[0] = now
                            done = min(max(counts.values()), need)
                            dl.emit({"type": "dl", "repo": repo, "phase": "downloading",
                                     "done": done, "total": need,
                                     "rate": done / max(now - started, 0.1)})
                    return super().update(n)

            self.emit({"type": "dl", "repo": repo, "phase": "downloading", "done": 0, "total": need})
            path = snapshot_download(repo, revision=info.sha, allow_patterns=patterns, token=token,
                                     tqdm_class=ProgressTqdm, max_workers=4)
            if not model_complete(path):
                raise RuntimeError("Download finished but some weight files are missing.")
            self.emit({"type": "dl", "repo": repo, "phase": "done", "path": path})
        except DownloadCancelled:
            self.emit({"type": "dl", "repo": repo, "phase": "cancelled"})
        except Exception as e:
            if self.cancel.is_set():
                self.emit({"type": "dl", "repo": repo, "phase": "cancelled"})
            else:
                traceback.print_exc()
                self.emit({"type": "dl", "repo": repo, "phase": "error", "message": str(e)})
        finally:
            self.active = None


# ------------------------------------------------------------- JS-facing API
class Api:
    """Every public method is callable from JS as window.pywebview.api.<name>()."""

    def __init__(self):
        self._window = None
        self._settings = load_settings()
        self._engine = Engine(self._emit)
        self._dl = Downloader(self._emit)
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._compat_cache = {}

    # plumbing
    def _emit(self, event):
        w = self._window
        if w is None:
            return
        try:
            w.evaluate_js(f"window.app && window.app.onEvent({json.dumps(event)})")
        except Exception:
            pass

    # state & settings
    def get_state(self):
        token = get_token()
        return {
            "settings": self._settings,
            "engine": {"state": self._engine.state, "model": self._engine.model_id},
            "download": self._dl.active,
            "installed": installed_models(self._settings["local_models"]),
            "hf_signed_in": bool(token),
            "cache_dir": str(HF_HUB_CACHE),
            "free_bytes": shutil.disk_usage(Path.home()).free,
            "log_file": str(LOG_FILE),
            "airllm_version": _pkg_version("airllm"),
            "app_version": APP_VERSION,
        }

    def save_settings(self, new):
        merged = dict(self._settings)
        merged.update(new or {})
        self._settings = clean_settings(merged)
        save_settings(self._settings)
        apply_native_look(self._window, self._settings)
        return self._settings

    def list_installed(self):
        return installed_models(self._settings["local_models"])

    # engine
    def load_model(self, model_id):
        if self._engine.state in ("loading", "generating"):
            return {"ok": False, "error": "The engine is busy."}
        m = find_installed(model_id, self._settings["local_models"])
        if not m:
            return {"ok": False, "error": "That model isn't downloaded yet."}
        if m["compat"] == "no":
            return {"ok": False, "error": m["reason"]}

        def run():
            if self._engine.load(m["id"], m["path"]):
                self._settings["last_model"] = m["id"]
                save_settings(self._settings)
        threading.Thread(target=run, daemon=True).start()
        return {"ok": True}

    def unload_model(self):
        if self._engine.state == "generating":
            return {"ok": False, "error": "Stop the reply first."}
        threading.Thread(target=self._engine.unload, daemon=True).start()
        return {"ok": True}

    def send(self, messages):
        if self._engine.state != "ready":
            return {"ok": False, "error": "Load a model first."}
        msgs = [{"role": m["role"], "content": str(m["content"])}
                for m in messages if m.get("role") in ("user", "assistant")]
        threading.Thread(target=self._engine.generate, args=(msgs, dict(self._settings)),
                         daemon=True).start()
        return {"ok": True}

    def stop(self):
        self._engine.stop_event.set()
        return True

    # browser
    def search_models(self, query="", sort="downloads"):
        sort = sort if sort in ("downloads", "likes", "last_modified", "trending_score") else "downloads"
        try:
            results = list(api_hf.list_models(
                search=(query or "").strip() or None, filter="llama",
                pipeline_tag="text-generation", sort=sort, limit=48,
                expand=["downloads", "likes", "safetensors", "gated", "lastModified"],
                token=get_token()))
        except Exception as e:
            return {"ok": False, "error": str(e)}
        installed = {m["id"] for m in installed_models(self._settings["local_models"])}
        items = []
        for m in results:
            items.append({
                "id": m.id, "downloads": m.downloads or 0, "likes": m.likes or 0,
                "gated": bool(m.gated), "params": (m.safetensors.total if m.safetensors else None),
                "bytes": estimate_bytes(m.safetensors), "installed": m.id in installed,
                "updated": m.last_modified.isoformat() if getattr(m, "last_modified", None) else None,
                "compat": self._compat_cache.get(m.id),
            })
        for it in items:
            if it["compat"] is None:
                self._pool.submit(self._check_compat_async, it["id"])
        return {"ok": True, "items": items, "free_bytes": shutil.disk_usage(Path.home()).free}

    def _compat_for(self, repo):
        if repo in self._compat_cache:
            return self._compat_cache[repo]
        try:
            p = hf_hub_download(repo, "config.json", token=get_token())
            status, reason = check_compat(json.loads(Path(p).read_text()))
        except Exception as e:
            name = type(e).__name__
            if "Gated" in name or "401" in str(e) or "403" in str(e):
                status, reason = "gated", "Gated: accept the license on huggingface.co and add your token in Settings."
            else:
                status, reason = "unknown", "Couldn't read this model's config."
        res = {"status": status, "reason": reason}
        if status != "unknown":
            self._compat_cache[repo] = res
        return res

    def _check_compat_async(self, repo):
        self._emit({"type": "compat", "repo": repo, **self._compat_for(repo)})

    def model_details(self, repo):
        token = get_token()
        try:
            info = api_hf.model_info(repo, files_metadata=True, token=token)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        weights, aux = select_files(info.siblings or [])
        size = sum((s.size or 0) for s in weights + aux)
        readme = ""
        try:
            p = hf_hub_download(repo, "README.md", token=token)
            readme = render_markdown(Path(p).read_text(errors="replace"), repo)
        except Exception:
            pass
        card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
        license_ = card.get("license") if hasattr(card, "get") else None
        installed = {m["id"] for m in installed_models(self._settings["local_models"])}
        return {
            "ok": True, "id": repo, "downloads": info.downloads or 0, "likes": info.likes or 0,
            "gated": bool(info.gated), "license": license_,
            "params": info.safetensors.total if getattr(info, "safetensors", None) else None,
            "size": size, "weight_files": len(weights),
            "format": ("safetensors" if weights and weights[0].rfilename.endswith(".safetensors")
                       else "bin" if weights else None),
            "updated": info.last_modified.isoformat() if getattr(info, "last_modified", None) else None,
            "compat": self._compat_for(repo), "readme_html": readme,
            "installed": repo in installed, "url": f"https://huggingface.co/{repo}",
            "limit_gb": self._limit_gb(),
            "free_bytes": shutil.disk_usage(Path.home()).free,
        }

    def download_model(self, repo):
        return self._dl.start(repo, self._limit_gb())

    def _limit_gb(self):
        """The user's download cap in GB, or None when downloads aren't limited."""
        return self._settings["size_limit_gb"] if self._settings["limit_downloads"] else None

    def cancel_download(self):
        self._dl.cancel.set()
        return True

    def delete_model(self, model_id):
        m = find_installed(model_id, self._settings["local_models"])
        if not m:
            return {"ok": False, "error": "Model not found."}
        if self._engine.model_id == m["id"]:
            if self._engine.state == "generating":
                return {"ok": False, "error": "Stop the reply first."}
            self._engine.unload()
        if m["kind"] == "local":   # never delete the user's own folder
            self._settings["local_models"] = [p for p in self._settings["local_models"] if p != m["path"]]
            save_settings(self._settings)
            return {"ok": True}
        cache = Path(HF_HUB_CACHE).resolve()
        repo_dir = Path(m["path"]).resolve().parents[1]   # .../models--org--name
        if cache not in repo_dir.parents or not repo_dir.name.startswith("models--"):
            return {"ok": False, "error": "Refusing to delete outside the Hugging Face cache."}
        shutil.rmtree(repo_dir)
        return {"ok": True}

    def add_local_model(self):
        res = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        if not res:
            return {"ok": False, "cancelled": True}
        path = str(res[0])
        if not model_complete(path):
            return {"ok": False, "error": "That folder doesn't contain config.json and model weights."}
        if path not in self._settings["local_models"]:
            self._settings["local_models"].append(path)
            save_settings(self._settings)
        return {"ok": True, "path": path}

    # Hugging Face account
    def hf_status(self):
        token = get_token()
        if not token:
            return {"signed_in": False}
        try:
            who = api_hf.whoami(token=token)
            return {"signed_in": True, "name": who.get("name"), "fullname": who.get("fullname")}
        except Exception as e:
            return {"signed_in": True, "name": None, "error": str(e)}

    def hf_sign_in(self, token):
        token = (token or "").strip()
        if not token.startswith("hf_"):
            return {"ok": False, "error": "Tokens start with “hf_”."}
        try:
            who = api_hf.whoami(token=token)
            login(token=token, add_to_git_credential=False, skip_if_logged_in=False)
            return {"ok": True, "name": who.get("name")}
        except Exception as e:
            return {"ok": False, "error": f"Token rejected: {e}"}

    def hf_sign_out(self):
        try:
            logout()
        except Exception:
            pass
        return {"ok": True}

    # misc
    def open_external(self, url):
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            webbrowser.open(url)
            return True
        return False

    def reveal(self, path):
        p = Path(path)
        if p.exists():
            subprocess.run(["open", "-R", str(p)], check=False)   # no shell
            return True
        return False


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "?"


# ----------------------------------------------------------- native macOS look
_native = {}


def _main_thread(fn):
    from PyObjCTools import AppHelper
    AppHelper.callAfter(fn)


def setup_native(window, api):
    """Hidden titlebar and a behind-window blur (frosted, mostly opaque via CSS)."""
    def work():
        import AppKit
        w = window.native
        w.standardWindowButton_(AppKit.NSWindowCloseButton).setHidden_(False)
        w.standardWindowButton_(AppKit.NSWindowMiniaturizeButton).setHidden_(False)
        w.standardWindowButton_(AppKit.NSWindowZoomButton).setHidden_(False)
        w.setHasShadow_(True)
        w.setOpaque_(False)
        w.setBackgroundColor_(AppKit.NSColor.clearColor())

        # Unified (empty) toolbar: taller titlebar, so the traffic lights sit at the
        # macOS 26 inset inside the sidebar's rounded corner. Clicks still reach the page.
        tb = AppKit.NSToolbar.alloc().initWithIdentifier_("airllm.main")
        tb.setShowsBaselineSeparator_(False)
        w.setToolbar_(tb)
        w.setToolbarStyle_(AppKit.NSWindowToolbarStyleUnified)
        w.setTitlebarSeparatorStyle_(AppKit.NSTitlebarSeparatorStyleNone)

        # pywebview makes the WKWebView the content view itself; put the blur at the
        # bottom of its subviews so the page draws on top of it.
        cv = w.contentView()
        bg = AppKit.NSVisualEffectView.alloc().initWithFrame_(cv.bounds())
        bg.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        bg.setMaterial_(AppKit.NSVisualEffectMaterialUnderWindowBackground)
        bg.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        bg.setState_(AppKit.NSVisualEffectStateFollowsWindowActiveState)
        cv.addSubview_positioned_relativeTo_(bg, AppKit.NSWindowBelow, None)
        _native["bg"] = bg   # the page paints a 95%-opaque layer over this blur

        _install_menu_items(window)
        apply_native_look(window, api._settings, on_main=True)
    _main_thread(work)


def apply_native_look(window, settings, on_main=False):
    if window is None or "bg" not in _native:
        return

    def work():
        import AppKit
        names = {"light": AppKit.NSAppearanceNameAqua, "dark": AppKit.NSAppearanceNameDarkAqua}
        name = names.get(settings["appearance"])
        window.native.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name) if name else None)
        solid = settings["reduce_transparency"]
        _native["bg"].setHidden_(solid)
        window.native.setOpaque_(solid)
        window.native.setBackgroundColor_(AppKit.NSColor.windowBackgroundColor() if solid
                                          else AppKit.NSColor.clearColor())
    work() if on_main else _main_thread(work)


def _install_menu_items(window):
    import AppKit
    from Foundation import NSObject

    def js(code):
        threading.Thread(target=lambda: window.evaluate_js(code), daemon=True).start()

    class MenuTarget(NSObject):
        def openSettings_(self, sender):
            js("window.app && app.openSettings()")

        def newChat_(self, sender):
            js("window.app && app.newChat()")

        def discover_(self, sender):
            js("window.app && app.show('discover')")

    target = MenuTarget.alloc().init()
    _native["menu_target"] = target    # keep a strong reference
    main = AppKit.NSApp.mainMenu()
    if main is None or main.numberOfItems() == 0:
        return
    app_menu = main.itemAtIndex_(0).submenu()
    item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Settings…", "openSettings:", ",")
    item.setTarget_(target)
    app_menu.insertItem_atIndex_(AppKit.NSMenuItem.separatorItem(), 1)
    app_menu.insertItem_atIndex_(item, 2)

    chat_menu = AppKit.NSMenu.alloc().initWithTitle_("Chat")
    for title, sel, key in (("New Chat", "newChat:", "n"), ("Discover Models", "discover:", "d")):
        it = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, sel, key)
        it.setTarget_(target)
        chat_menu.addItem_(it)
    chat_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Chat", None, "")
    chat_item.setSubmenu_(chat_menu)
    main.insertItem_atIndex_(chat_item, min(2, main.numberOfItems()))


def brand_process():
    """Show 'AirLLM' and our icon in the Dock/menu bar instead of 'Python'."""
    try:
        import AppKit
        from Foundation import NSBundle
        info = NSBundle.mainBundle().infoDictionary()
        info["CFBundleName"] = "AirLLM"
        info["CFBundleDisplayName"] = "AirLLM"
        app = AppKit.NSApplication.sharedApplication()
        if ICON.exists():
            app.setApplicationIconImage_(AppKit.NSImage.alloc().initWithContentsOfFile_(str(ICON)))
    except Exception:
        traceback.print_exc()


def main():
    webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] = True   # buttons in headers stay clickable
    brand_process()
    api = Api()
    window = webview.create_window(
        "AirLLM", url=str(UI_INDEX), js_api=api, width=1180, height=780,
        min_size=(940, 600), frameless=True, easy_drag=False, transparent=True,
        background_color="#000000", text_select=True)
    api._window = window
    window.events.shown += lambda: setup_native(window, api)
    threading.Thread(target=api._engine.warm_up, daemon=True).start()
    webview.start(debug=bool(os.environ.get("AIRLLM_GUI_DEBUG")))


if __name__ == "__main__":
    main()
