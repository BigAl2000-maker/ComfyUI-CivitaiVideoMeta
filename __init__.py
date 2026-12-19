"""Civitai Video Metadata - writes Civitai-readable generation data into saved videos.

Put it after VHS Video Combine (wire its Filenames output in). For every MP4/WebM the
save node produced - including the "-audio" file that VHS creates without any
metadata - it rewrites the container tags (no re-encode):

  prompt      the ComfyUI API prompt        (drag the video back into ComfyUI)
  workflow    the ComfyUI workflow          (Civitai shows it as "ComfyUI workflow")
  parameters  A1111 text: prompt, steps, sampler, seed, size, model + LoRA hashes
              (Civitai fills prompt, settings and resources from this)

The first-frame PNG that VHS saves gets the same `parameters` text chunk.
"""

import json
import os
import shutil
import subprocess
import tempfile

import folder_paths

from . import civitai_meta_core as C

_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
_CACHE_PATH = os.path.join(_NODE_DIR, "hash_cache.json")
_VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".webm", ".mkv")


def _ffmpeg():
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and os.path.exists(p):
            return p
    except Exception:
        pass
    p = shutil.which("ffmpeg")
    if p:
        return p
    raise RuntimeError("[Civitai Video Metadata] ffmpeg not found (install ffmpeg or imageio-ffmpeg)")


def _load_cache():
    try:
        with open(_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(cache):
    try:
        with open(_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=1)
    except Exception as e:
        print("[Civitai Video Metadata] could not write hash cache:", e)


def _full_path(name, kind):
    order = {
        "model": ["diffusion_models", "unet", "checkpoints"],
        "lora": ["loras"],
        "vae": ["vae"],
    }.get(kind, [])
    folders = order + [k for k in folder_paths.folder_names_and_paths.keys() if k not in order]
    candidates = [name, name.replace("\\", "/"), name.replace("/", os.sep)]
    for folder in folders:
        for n in candidates:
            try:
                p = folder_paths.get_full_path(folder, n)
            except Exception:
                p = None
            if p and os.path.isfile(p):
                return p
    return None


def _size_of(files):
    for f in files:
        if f.lower().endswith(".png"):
            try:
                from PIL import Image
                with Image.open(f) as im:
                    return im.size
            except Exception:
                pass
    for f in files:
        if f.lower().endswith(_VIDEO_EXTS):
            ffprobe = shutil.which("ffprobe")
            if not ffprobe:
                break
            try:
                out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                                      "-show_entries", "stream=width,height", "-of", "json", f],
                                     capture_output=True, text=True, check=True).stdout
                s = json.loads(out)["streams"][0]
                return int(s["width"]), int(s["height"])
            except Exception:
                pass
    return None, None


def _rewrite_video(path, tags):
    ext = os.path.splitext(path)[1].lower()
    fd, meta_path = tempfile.mkstemp(suffix=".txt", prefix="civmeta_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(C.ffmetadata(tags))
    tmp_out = path + ".civtmp" + ext
    args = [_ffmpeg(), "-v", "error", "-y", "-i", path, "-f", "ffmetadata", "-i", meta_path,
            "-map", "0", "-map_metadata", "1", "-c", "copy"]
    if ext in (".mp4", ".mov", ".m4v"):
        args += ["-movflags", "use_metadata_tags+faststart"]
    args.append(tmp_out)
    try:
        subprocess.run(args, capture_output=True, check=True)
        os.replace(tmp_out, path)
    except subprocess.CalledProcessError as e:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise RuntimeError("[Civitai Video Metadata] ffmpeg failed on %s:\n%s"
                           % (path, e.stderr.decode("utf-8", "replace")))
    finally:
        os.remove(meta_path)


def _add_png_parameters(path, parameters):
    try:
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        with Image.open(path) as im:
            im.load()
            info = PngInfo()
            for k, v in (im.text or {}).items():
                if k != "parameters":
                    info.add_text(k, v)
            info.add_text("parameters", parameters)
            im.save(path + ".civtmp.png", pnginfo=info, compress_level=4)
        os.replace(path + ".civtmp.png", path)
    except Exception as e:
        print("[Civitai Video Metadata] PNG not updated (%s): %s" % (path, e))


class CivitaiVideoMetadata:
    DESCRIPTION = ("Writes Civitai-readable metadata (prompt, workflow and an A1111 "
                   "'parameters' tag with model and LoRA hashes) into the videos a VHS "
                   "Video Combine node saved, including its -audio file.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "filenames": ("VHS_FILENAMES", {"tooltip": "Filenames output of VHS Video Combine."}),
                "positive_prompt": ("STRING", {"forceInput": True,
                                               "tooltip": "The prompt text actually used."}),
                "seed": ("INT", {"forceInput": True,
                                 "tooltip": "Seed of the sampler that made the selected video."}),
                "hash_files": (["model + LoRAs + VAE", "all model files", "off"],
                               {"default": "model + LoRAs + VAE",
                                "tooltip": "Hashes let Civitai link the resources. Each file is "
                                           "hashed once and cached in hash_cache.json."}),
                "lora_tags_in_prompt": ("BOOLEAN", {"default": True,
                                                    "tooltip": "Append <lora:name:weight> tags to "
                                                               "the recorded prompt. Civitai only "
                                                               "gets LoRA strengths this way."}),
                "update_png": ("BOOLEAN", {"default": True,
                                           "tooltip": "Also add 'parameters' to the first-frame PNG."}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"forceInput": True}),
                "steps_override": ("INT", {"default": 0, "min": 0, "max": 1000,
                                           "tooltip": "0 = read from the workflow."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO",
                       "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VHS_FILENAMES", "STRING")
    RETURN_NAMES = ("filenames", "parameters")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"

    def run(self, filenames, positive_prompt, seed, hash_files, lora_tags_in_prompt,
            update_png, negative_prompt=None, steps_override=0, prompt=None,
            extra_pnginfo=None, unique_id=None):
        files = list(filenames[1]) if isinstance(filenames, (list, tuple)) and len(filenames) > 1 else []
        if not files:
            print("[Civitai Video Metadata] no files received - nothing to do.")
            return {"ui": {"text": ["no files"]}, "result": (filenames, "")}

        api = prompt if isinstance(prompt, dict) else {}
        used = C.ancestors(api, [unique_id]) if unique_id is not None else set(api)
        first, hires = C.read_sampling(api, used)
        if steps_override:
            first["steps"] = steps_override
        model_files = C.collect_files(api, used)

        hashes = {}
        if hash_files != "off":
            cache = _load_cache()
            for f in model_files:
                if hash_files != "all model files" and f["kind"] == "other":
                    continue
                p = _full_path(f["name"], f["kind"])
                if not p:
                    print("[Civitai Video Metadata] file not found, no hash: %s" % f["name"])
                    continue
                h = C.sha256_file(p, cache)
                if h:
                    hashes[f["name"]] = h
            _save_cache(cache)

        width, height = _size_of(files)
        parameters = C.build_parameters(positive_prompt, negative_prompt, seed, first, hires,
                                        model_files, hashes, width, height,
                                        lora_tags=lora_tags_in_prompt)
        if "steps" not in first:
            print("[Civitai Video Metadata] WARNING: steps not found - set steps_override, "
                  "otherwise Civitai ignores the parameters tag.")

        tags = {}
        if prompt is not None:
            tags["prompt"] = json.dumps(prompt)
        if isinstance(extra_pnginfo, dict):
            for k, v in extra_pnginfo.items():
                tags[k] = json.dumps(v)
        tags["parameters"] = parameters

        done = []
        for f in files:
            low = f.lower()
            if low.endswith(_VIDEO_EXTS) and os.path.isfile(f):
                _rewrite_video(f, tags)
                done.append(os.path.basename(f))
            elif low.endswith(".png") and update_png and os.path.isfile(f):
                _add_png_parameters(f, parameters)
                done.append(os.path.basename(f))

        print("[Civitai Video Metadata] written to: " + ", ".join(done))
        print("[Civitai Video Metadata] parameters:\n" + parameters)
        return {"ui": {"text": [parameters]}, "result": (filenames, parameters)}


NODE_CLASS_MAPPINGS = {"CivitaiVideoMetadata": CivitaiVideoMetadata}
NODE_DISPLAY_NAME_MAPPINGS = {"CivitaiVideoMetadata": "Civitai Video Metadata 🏷"}
