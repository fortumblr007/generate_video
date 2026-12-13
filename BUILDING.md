# Build and deploy

The Dockerfile bakes ComfyUI, its custom nodes, both Wan 2.2 diffusion models,
the text encoder, VAE, LoRAs, and RIFE checkpoint into one serverless image.
Plan for a large build and registry upload.
It also bakes the selectable preset LoRAs. Assume the Position high/low are the
same files as `readyforbj_WAN22_000001250` high/low from
`creatormirai/AssumethePosition` at `6dc25ae278b05261d7bac5c3b6a87420223db6a9`.
Airblow high/low come from `helpfff/airblow` at
`73876392857cd0c3d397ec0656de7e79d2dbd213`. Clothes on/off and Sudden outfit
change are high-noise only, from `dnad244/wan_random_loras` at
`dcc7b8bdb6668741ec4184884a33fac73710d498`. Tittdrop high/low come from
`billybuckets/tittdrppp` at `3d4e10f281c7d0b0a3abeb7b2da3d3615856701b`.
Intimate Contact high/low come from `jacobtaylor00124/runup` at
`7e52821eaab551b7e225d1f0dc8869e8b33350c8`. Blowbang high comes from
`fdrtyu/High_Blowbang` at `1ccd981177d55df374dca0e538e2766e208a0245` and low
from `fdrtyu/Low_Blowbang` at `1d8142cbdf40e781f799a169bd023f547d5eb9dc`.
Arm squeeze high/low come from `TechScribe42/wan22-pub-lora` at
`3adb9ce114f06587eb5c488618e7d49a7acd9a39`. Posing nude high/low come from
`wxwhj/lora` at `7dfb4696ffdd9c72a729bf9d9cec424998537eb7`. Catwalk high/low
come from `Chitap78/wansf22` at `1837f61c570ec79960f8996d0ccd46576b1a1523`.
Each file is checked against its pinned SHA-256 during the build. These public
files do not require a Hugging Face token or a RunPod Network Volume.

The image installs `huggingface_hub` near the start of the build, which
provides the `hf` CLI used by all baked Hugging Face artifact downloads. The
same Docker layer runs `hf --help` so the build fails early if the CLI was not
installed correctly.

## Build locally

Start Docker Desktop, then run from this repository directory. The default
build reproduces the existing base image and Wan 2.2 model pair:

```powershell
docker build --progress=plain --tag <registry>/generate-video-ksampler:model-retention .
docker push <registry>/generate-video-ksampler:model-retention
```

To bake a different compatible high/low Wan model pair or use another base
image, override the build arguments:

```powershell
docker build --progress=plain `
  --build-arg BASE_IMAGE=<base-image:tag> `
  --build-arg WAN_HIGH_NOISE_MODEL_URI=<high-noise-hf-uri> `
  --build-arg WAN_LOW_NOISE_MODEL_URI=<low-noise-hf-uri> `
  --build-arg WAN_HIGH_NOISE_MODEL_SHA256=<high-noise-sha256> `
  --build-arg WAN_LOW_NOISE_MODEL_SHA256=<low-noise-sha256> `
  --build-arg MODEL_REFRESH=<unique-build-value> `
  --tag <registry>/generate-video-ksampler:<new-tag> .

docker push <registry>/generate-video-ksampler:<new-tag>
```

All baked Hugging Face artifacts are downloaded with the Hugging Face CLI
from `hf://` URIs. The two diffusion models are deliberately stored under the
canonical filenames already referenced by every workflow. This means changing the two URIs does
not require editing six workflow files. The replacement files must remain
compatible with the workflows' Wan 2.2 I2V high-noise and low-noise stages.
The SHA-256 arguments make the build fail instead of silently baking an
unexpected or incomplete model. Change `MODEL_REFRESH` for a deliberate fresh
download when rebuilding the same commit and URIs. The v1.17 refresh also
avoids restoring the large cached model layers that consumed most of the Hub's
30-minute build window in v1.16; the verified model files remain the same.

Replace `<registry>` with the Docker Hub or private-registry namespace used by
the RunPod endpoint, then update the endpoint to the new immutable tag.

The `.dockerignore` file keeps Git metadata, tests, bytecode, and local logs out
of the image build context.

At startup the worker logs both host RAM and its cgroup RAM limit. ComfyUI runs
with pinned-memory offloading disabled because RunPod exposes host-wide RAM to
ComfyUI even when the worker has a much smaller cgroup limit. Disk-backed model
loading and no node-output cache further reduce RAM pressure from the two 14B
models. The handler also gives cgroup measurements precedence over ComfyUI's
host-wide `/system_stats` when deciding whether model retention is safe.

## Request model retention

Send a real JSON boolean in each request:

```json
{
  "input": {
    "prompt": "your prompt",
    "keep_models_loaded": true
  }
}
```

Omitting the option, or setting it to `false`, preserves the original behavior
and unloads all models at the end of the job.

## Verify after deployment

1. Keep at least one worker warm and submit two jobs to the same worker.
2. Confirm the worker log contains:

   ```text
   Model retention configured: keep_models_loaded=True, unload_all_models=False
   ```

3. At the end of that job, `VRAMdebug: freed memory` should no longer show the
   previous forced release of roughly 14.57 GB.
4. Compare the second job's `Requested to load` timings with the baseline. Some
   selective model eviction can still occur when ComfyUI needs VRAM.
