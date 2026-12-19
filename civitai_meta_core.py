"""Pure helpers for Civitai-readable video metadata (no ComfyUI / torch imports).

Civitai's current video reader (civitai/src/utils/metadata/video-tags.ts) reads the
container tags `prompt`, `workflow`, `parameters` and `extraMetadata` from MP4
(QuickTime `mdta` keys, written by ffmpeg with `-movflags use_metadata_tags`) and from
WebM/MKV (global tags). The parser package @civitai/generation-metadata tries the
Automatic1111 parser FIRST, and it only needs a `parameters` string that contains
"Steps: ". When `prompt`/`workflow` are present as well, the ComfyUI workflow is
attached to the post too.

Resource matching on Civitai compares hash VALUES (AutoV2 = first 10 hex chars of the
file's SHA256, or the full SHA256). LoRA strength only travels via <lora:name:weight>
tags in the prompt, paired with a "Lora hashes" entry of the same name.
"""

import hashlib
import json
import os
import re

MODEL_EXTS = (".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".sft", ".bin")

# Nodes that only forward one of their inputs.
PASSTHROUGH = {
    "Any Switch (rgthree)",
    "Reroute",
    "ThreeWaySwitch",
    "PixaromaSwitch",
}

CONST_KEYS = ("value", "seed", "int", "float", "number", "Value", "noise_seed")

CIVITAI_SAMPLER_MAP = {
    "euler_ancestral": "Euler a", "euler": "Euler", "lms": "LMS", "heun": "Heun",
    "dpm_2": "DPM2", "dpm_2_ancestral": "DPM2 a", "dpmpp_2s_ancestral": "DPM++ 2S a",
    "dpmpp_2m": "DPM++ 2M", "dpmpp_sde": "DPM++ SDE", "dpmpp_2m_sde": "DPM++ 2M SDE",
    "dpmpp_3m_sde": "DPM++ 3M SDE", "dpm_fast": "DPM fast", "dpm_adaptive": "DPM adaptive",
    "ddim": "DDIM", "plms": "PLMS", "uni_pc_bh2": "UniPC", "uni_pc": "UniPC", "lcm": "LCM",
}

_TAG_NAME_STRIP = re.compile(r"[^a-zA-Z0-9_.\-]+")


# ------------------------------------------------------------------ graph walking

def is_link(v):
    return (isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int))
            and isinstance(v[1], (int, float)) and not isinstance(v[1], bool))


def ancestors(prompt, start_ids):
    """All node ids upstream of start_ids (inclusive) in an API prompt."""
    seen, stack = set(), [str(s) for s in start_ids]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in prompt:
            continue
        seen.add(nid)
        for v in (prompt[nid].get("inputs") or {}).values():
            if is_link(v):
                stack.append(str(v[0]))
    return seen


def _passthrough_target(prompt, node):
    inputs = node.get("inputs") or {}
    cls = node.get("class_type")
    if cls == "ThreeWaySwitch":
        sel = resolve(prompt, inputs.get("selection_setting"))
        if isinstance(sel, (int, float)):
            v = inputs.get("input_%d" % int(sel))
            if is_link(v):
                return v
    if cls == "PixaromaSwitch":
        # active input is chosen in the UI; the API prompt only carries the links
        pass
    for k in sorted(inputs):
        if is_link(inputs[k]) and k not in ("selection_setting",):
            return inputs[k]
    return None


def deref(prompt, v, depth=0):
    """Follow a link through pass-through nodes; return the real source node id."""
    while is_link(v) and depth < 32:
        nid = str(v[0])
        node = prompt.get(nid)
        if node is None:
            return None
        if node.get("class_type") in PASSTHROUGH:
            v = _passthrough_target(prompt, node)
            depth += 1
            continue
        return nid
    return None


def resolve(prompt, v, depth=0):
    """A widget value, following links to constant/primitive nodes."""
    if not is_link(v):
        return v
    if depth > 32:
        return None
    nid = deref(prompt, v)
    if nid is None:
        return None
    inputs = prompt[nid].get("inputs") or {}
    for k in CONST_KEYS:
        if k in inputs:
            return resolve(prompt, inputs[k], depth + 1)
    return None


def read_sampling(prompt, node_ids):
    """Steps/sampler/scheduler/cfg of the first pass, and the upscale pass if any."""
    first, hires = [], []
    for nid in node_ids:
        node = prompt[nid]
        cls = node.get("class_type")
        inp = node.get("inputs") or {}
        rec = {}
        if cls == "SamplerCustomAdvanced":
            sig = deref(prompt, inp.get("sigmas"))
            if sig and prompt[sig].get("class_type") == "BasicScheduler":
                si = prompt[sig]["inputs"]
                rec["steps"] = resolve(prompt, si.get("steps"))
                rec["scheduler"] = resolve(prompt, si.get("scheduler"))
                rec["denoise"] = resolve(prompt, si.get("denoise"))
            smp = deref(prompt, inp.get("sampler"))
            if smp and prompt[smp].get("class_type") == "KSamplerSelect":
                rec["sampler"] = resolve(prompt, prompt[smp]["inputs"].get("sampler_name"))
            gd = deref(prompt, inp.get("guider"))
            if gd:
                gcls = prompt[gd].get("class_type")
                if gcls == "BasicGuider":
                    rec["cfg"] = 1.0
                elif gcls in ("CFGGuider", "DualCFGGuider"):
                    rec["cfg"] = resolve(prompt, prompt[gd]["inputs"].get("cfg"))
        elif cls in ("KSampler", "KSamplerAdvanced", "KSampler (Efficient)"):
            rec["steps"] = resolve(prompt, inp.get("steps"))
            rec["scheduler"] = resolve(prompt, inp.get("scheduler"))
            rec["sampler"] = resolve(prompt, inp.get("sampler_name"))
            rec["cfg"] = resolve(prompt, inp.get("cfg"))
            rec["denoise"] = resolve(prompt, inp.get("denoise", 1.0))
        else:
            continue
        if not isinstance(rec.get("steps"), (int, float)):
            continue
        d = rec.get("denoise")
        (hires if isinstance(d, (int, float)) and d < 0.999 else first).append(rec)

    def agree(recs):
        out = {}
        for key in ("steps", "scheduler", "sampler", "cfg", "denoise"):
            vals = {json.dumps(r.get(key)) for r in recs if r.get(key) is not None}
            if len(vals) == 1:
                out[key] = json.loads(vals.pop())
        return out

    return agree(first), agree(hires)


def collect_files(prompt, node_ids):
    """Model files referenced by the used nodes.

    Returns a list of dicts: {kind, key, name, strength} where kind is
    model / lora / vae / other and name is the value as ComfyUI knows it.
    """
    found, seen = [], set()

    def add(kind, key, name, strength=None):
        sig = (kind, name)
        if sig in seen:
            return
        seen.add(sig)
        found.append({"kind": kind, "key": key, "name": name, "strength": strength})

    for nid in sorted(node_ids):
        node = prompt[nid]
        cls = node.get("class_type") or ""
        inp = node.get("inputs") or {}
        for key, v in inp.items():
            if isinstance(v, str) and v.lower().endswith(MODEL_EXTS):
                if key in ("unet_name", "ckpt_name"):
                    add("model", key, v)
                elif key == "lora_name":
                    add("lora", key, v, resolve(prompt, inp.get("strength_model", inp.get("strength"))))
                elif key == "vae_name":
                    add("vae", key, v)
                else:
                    add("other", key, v)
            elif isinstance(v, str) and v.lstrip().startswith("{") and '"loras"' in v:
                # Pixaroma LoRA Loader and similar: JSON state with a "loras" list
                try:
                    state = json.loads(v)
                except Exception:
                    continue
                for e in state.get("loras") or []:
                    if not isinstance(e, dict) or not e.get("on", True):
                        continue
                    name = e.get("name") or e.get("lora")
                    if isinstance(name, str) and name.lower().endswith(MODEL_EXTS):
                        add("lora", "loras", name, e.get("sm", e.get("strength")))
            elif isinstance(v, dict) and cls == "Power Lora Loader (rgthree)":
                if v.get("on") and isinstance(v.get("lora"), str):
                    add("lora", key, v["lora"], v.get("strength"))
    return found


# --------------------------------------------------------------------- hashing

def sha256_file(path, cache):
    try:
        st = os.stat(path)
    except OSError:
        return None
    real = os.path.realpath(path)
    ent = cache.get(real)
    if ent and ent.get("size") == st.st_size and ent.get("mtime") == int(st.st_mtime):
        return ent["sha256"]
    for side in (path + ".sha256", os.path.splitext(path)[0] + ".sha256"):
        try:
            with open(side, "r", encoding="utf-8") as f:
                tok = f.read().strip().split()[0].lower()
            if re.fullmatch(r"[0-9a-f]{64}", tok):
                cache[real] = {"size": st.st_size, "mtime": int(st.st_mtime), "sha256": tok}
                return tok
        except Exception:
            pass
    print("[Civitai Video Metadata] hashing %s (%.1f GB, once - result is cached)"
          % (os.path.basename(path), st.st_size / 1e9))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    cache[real] = {"size": st.st_size, "mtime": int(st.st_mtime), "sha256": digest}
    return digest


# ------------------------------------------------------------ A1111 parameters

def stem(name):
    return os.path.splitext(os.path.basename(str(name).replace("\\", "/")))[0]


def lora_tag_name(name):
    return _TAG_NAME_STRIP.sub("_", stem(name)).strip("_")


def civitai_sampler_name(sampler, scheduler):
    s = str(sampler or "")
    key = s[:-4] if s.endswith("_gpu") and s not in CIVITAI_SAMPLER_MAP else s
    if key in CIVITAI_SAMPLER_MAP:
        n = CIVITAI_SAMPLER_MAP[key]
        if scheduler == "karras":
            n += " Karras"
        elif scheduler == "exponential":
            n += " Exponential"
        return n
    return s


def _num(v):
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _quote(v):
    s = str(v)
    if any(c in s for c in ',:"\n'):
        return json.dumps(s)
    return s


def build_parameters(positive, negative, seed, first, hires, files, hashes, width, height,
                     lora_tags=True):
    """Assemble an A1111 infotext string. `hashes` maps file name -> sha256."""
    prompt = (positive or "").strip()
    lora_hash_parts, hash_json = [], {}
    tags = []
    for f in files:
        h = hashes.get(f["name"])
        short = h[:10] if h else None
        if f["kind"] == "model" and short and "model" not in hash_json:
            hash_json["model"] = short
        elif f["kind"] == "lora":
            tn = lora_tag_name(f["name"])
            if not tn:
                continue
            w = f.get("strength")
            if lora_tags and isinstance(w, (int, float)) and w > 0:
                tags.append("<lora:%s:%s>" % (tn, _num(round(float(w), 4))))
            if short:
                lora_hash_parts.append("%s: %s" % (tn, short))
        elif short:
            hash_json[stem(f["name"])] = short
    if tags:
        prompt = (prompt + "\n" if prompt else "") + " ".join(tags)

    details = []
    if first.get("steps") is not None:
        details.append(("Steps", _num(first["steps"])))
    if first.get("sampler"):
        details.append(("Sampler", civitai_sampler_name(first["sampler"], first.get("scheduler"))))
    if first.get("scheduler"):
        details.append(("Schedule type", first["scheduler"]))
    if first.get("cfg") is not None:
        details.append(("CFG scale", _num(first["cfg"])))
    if seed is not None:
        details.append(("Seed", str(int(seed))))
    if width and height:
        details.append(("Size", "%dx%d" % (width, height)))
    model = next((f for f in files if f["kind"] == "model"), None)
    if model:
        if hashes.get(model["name"]):
            details.append(("Model hash", hashes[model["name"]][:10]))
        details.append(("Model", stem(model["name"])))
    if hires.get("denoise") is not None:
        details.append(("Denoising strength", _num(hires["denoise"])))
    if hires.get("steps") is not None:
        details.append(("Hires steps", _num(hires["steps"])))
    if lora_hash_parts:
        details.append(("Lora hashes", json.dumps(", ".join(lora_hash_parts))))
    if hash_json:
        details.append(("Hashes", json.dumps(hash_json, separators=(", ", ": "))))
    details.append(("Version", "ComfyUI"))

    line = ", ".join("%s: %s" % (k, v if k in ("Lora hashes", "Hashes") else _quote(v))
                     for k, v in details)
    out = prompt
    if negative and negative.strip():
        out += "\nNegative prompt: " + negative.strip()
    return out + "\n" + line


def ffmetadata(tags):
    """FFMETADATA1 file content for a dict of tag -> string."""
    def esc(s):
        s = str(s)
        for a, b in (("\\", "\\\\"), (";", "\\;"), ("#", "\\#"), ("=", "\\="), ("\n", "\\\n")):
            s = s.replace(a, b)
        return s
    lines = [";FFMETADATA1"]
    for k, v in tags.items():
        lines.append("%s=%s" % (k, esc(v)))
    return "\n".join(lines) + "\n"
