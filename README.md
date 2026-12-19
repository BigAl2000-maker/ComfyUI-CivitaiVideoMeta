# ComfyUI Civitai Video Metadata

A ComfyUI node that writes **Civitai-readable generation data** into the videos saved by
**VHS Video Combine** (ComfyUI-VideoHelperSuite). When you post the video on Civitai, the
prompt, sampler settings, seed, size, model and LoRAs (with strengths) and the ComfyUI workflow
are filled in automatically.

## Why

- Civitai reads the MP4/WebM container tags `prompt`, `workflow`, `parameters` and
  `extraMetadata`. Its Automatic1111 parser runs first and only needs a `parameters` tag.
- Civitai's ComfyUI parser understands classic graphs (KSampler, CLIPTextEncode,
  LoraLoader). With custom prompt, sampler or LoRA nodes (MiniMax H3, Pixaroma, ...) it
  finds no prompt and no resources.
- When VHS adds the audio track, the resulting `-audio.mp4` loses **all** metadata. Only
  the silent MP4 keeps the workflow.

This node fixes all three. It needs no re-encode, only a fast `ffmpeg -c copy` remux.

## What it writes

For every video in the `Filenames` output of VHS Video Combine (including `-audio.mp4`):

| Tag | Content | Used for |
|---|---|---|
| `prompt` | ComfyUI API prompt | dragging the video back into ComfyUI |
| `workflow` | ComfyUI workflow | "ComfyUI workflow" copy button on Civitai |
| `parameters` | A1111-style infotext | prompt, settings and resources on Civitai |

Example `parameters`:

```
<your prompt>
<lora:minimax_h3_turbo_v4_step600_pruned_comfyui:0.45>
Steps: 8, Sampler: er_sde, Schedule type: beta, CFG scale: 1, Seed: 763981002745849, Size: 1248x1664, Model hash: e02adb40d9, Model: my_model, Denoising strength: 0.5, Hires steps: 3, Lora hashes: "minimax_h3_turbo_v4_step600_pruned_comfyui: 14693b034f", Hashes: {"model": "e02adb40d9", ...}, Version: ComfyUI
```

The first-frame PNG that VHS saves gets the same `parameters` text chunk.

## Installation

```
cd ComfyUI/custom_nodes
git clone https://github.com/BigAl2000-maker/ComfyUI-CivitaiVideoMeta
```

Restart ComfyUI. It needs no extra Python packages. `ffmpeg` must be available, which is
already the case if VHS works (imageio-ffmpeg or ffmpeg on PATH).

## Usage

Add **Civitai Video Metadata 🏷** (category *Video Helper Suite*) after your VHS Video Combine node:

| Input | Connect / set |
|---|---|
| `filenames` | `Filenames` output of VHS Video Combine |
| `positive_prompt` | the prompt text that was actually used |
| `seed` | the seed of the sampler that produced this video |
| `negative_prompt` (optional) | negative prompt text |
| `hash_files` | `model + LoRAs + VAE` (default), `all model files`, or `off` |
| `lora_tags_in_prompt` | appends `<lora:name:weight>` tags. This is the only way Civitai records LoRA strengths |
| `update_png` | also add `parameters` to the first-frame PNG |
| `steps_override` | `0` reads the steps from the workflow, any other value overrides them |

The node reads steps, sampler, scheduler and CFG from the workflow graph. It understands
`SamplerCustomAdvanced` + `BasicScheduler` + `KSamplerSelect` and `KSampler`, including
rgthree Any Switch, ThreeWaySwitch and subgraphs. A second sampler with denoise < 1 is
recorded as `Denoising strength` / `Hires steps`. LoRAs come from `LoraLoader`,
rgthree Power Lora Loader and loaders that store a JSON `loras` list (e.g. Pixaroma).
The node only counts nodes that actually feed the saved video.

The node also outputs `filenames` (pass-through) and the `parameters` string.

### Hashes

Civitai links resources by hash (AutoV2 = first 10 hex chars of SHA-256). Each file is
hashed once and cached in `hash_cache.json` inside the node folder. The first run with a
large diffusion model can take a few minutes. A `<model>.sha256` file next to a model is
used if present.

## License

MIT, see [LICENSE](LICENSE).
