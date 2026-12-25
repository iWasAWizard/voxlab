# voxlab

A self-hosted voice workshop built on the three Qwen3-TTS 1.7B checkpoints. You can create voices by cloning a sample, by describing them, or by blending and mutating voices you already have. Every voice can then speak with emotion through one pipeline, and the same library is exposed to Home Assistant (Wyoming) and to roleplay frontends (OpenAI-compatible `/v1/audio/speech`).

## How it works

```
             +------------------- voxlab container (one 3090) -------------------+
 browser --> | web UI + REST API                                                  |
 SillyTavern | /v1/audio/speech (OpenAI)      --> plan --> render (Base, ICL)    |
 HA -------> | Wyoming :10220 (streaming)          ^                              |
             |                                     |                              |
             |  Base (resident)   CustomVoice / VoiceDesign / vocal separator     |
             |                    (load on demand, unload when idle)              |
             +---------------|----------------------------------|-----------------+
                             v  http://IP:PORT                  v  tcp://IP:PORT
                   llama.cpp (qwen3-4b)                faster-whisper (Wyoming)
                   emotion + speaker tagging           reference transcripts
```

Every voice, however it was made, ends up as the same three things: a speaker embedding (x-vector), a neutral reference clip, and that clip's transcript. All runtime speech goes through Base in ICL mode. VoiceDesign only runs when you create a voice, and CustomVoice only runs when you import a preset or compute emotion vectors, so they spend most of their time unloaded.

### Creating voices

- **Clone**: upload a file or record in the browser. Cleanup (high-pass, trim, loudness) and optional UVR-style vocal isolation (MelBand RoFormer via `audio-separator`) run first, then faster-whisper writes the transcript, which you can edit.
- **Design**: describe a voice, roll a few candidates with VoiceDesign, and keep one. The kept candidate becomes the voice's reference, which stops the identity from re-rolling on every line.
- **Preset**: render one of the CustomVoice speakers and keep it as a regular voice.
- **Blend**: N parents with weights. Two parents use slerp; more use a weighted spherical mean. Norms are interpolated separately, because Qwen's x-vectors aren't unit length.
- **Mutate**:
  - perturb gives random siblings at a set cosine distance
  - direction computes `x + α(B − A)`
  - emotion bake permanently shifts a voice's neutral delivery
  - prosody swap is experimental: this voice's x-vector paired with another voice's ICL codes
- **Bake reference**: re-render a voice from its vector and adopt that render as its ICL reference. Use it on any blend or mutation that sounds unstable.

### Emotion

The method comes from training-free x-vector emotion arithmetic on Qwen3-TTS Base (arXiv 2606.05367, code at github.com/danielbrito91/xvector-emotion-arithmetic). An emotion vector is `mean(x_emotional) − mean(x_neutral)`, averaged over several speakers, and it's applied as `x_voice + α·τ` while the voice's neutral ICL reference stays in place.

For each segment, emotion is resolved in this order:

1. **Inline tags** you or the LLM wrote: `[angry]`, `[angry:2.2]`, `[neutral]`, `[voice:Name]`, `[pause:400]`.
2. **LLM tagging** (optional): qwen3-4b on llama.cpp labels untagged segments with emotion and intensity, and attributes dialogue to characters. The segmentation is done by rules first, so the LLM can never rewrite your text. If the LLM is down, rendering carries on untagged.
3. **Clip bank**: if the voice has a recorded or kept clip for that emotion, the clip is used as the prompt.
4. **Emotion set**: otherwise the active set's vector is applied with α = intensity × the voice's emotion scale.

Emotion sets can come from three sources, and the Compare tab lets you A/B them:

- **CustomVoice**: renders preset speakers neutral and emotional via instruct, then embeds the renders with Base. It's self-contained, and it's untested.
- **ESD**: the dataset the paper used. Mount it at `/esd`. Check its license yourself.
- **Your clip banks**: learned from your own voices' emotion clips.

### Quality, cache and calibration

- **Render cache.** Each sentence is cached under a hash of everything that shapes the raw model output: checkpoint commit, text, language, the exact speaker embedding after emotion math, the ICL reference, the sampling settings, the seed and the take count. A repeated Home Assistant phrase plays from disk. Loudness and speed are applied after the cache, so changing them reuses cached audio. With `cache.include_unseeded` on (the default), unseeded renders are cached too, so a repeated line always comes back as the same take. The Speak tab leaves the cache off by default so that re-rendering gives you a new take.
- **Loudness.** Every sentence is normalized to `synth.output_lufs` (-18 by default) with a -1 dBFS peak ceiling, so voices match in level. Clips shorter than half a second use an RMS estimate instead.
- **Similarity and best-of-N.** Each sentence is re-embedded and compared, by cosine, with the voice's neutral x-vector. With `takes` above 1, the closest of N seeds wins. Emotion vectors move the embedding on purpose, so similarity drops as α rises. Treat the drift warning as a relative signal and tune `synth.drift_warn` once you've seen real numbers.
- **Calibration grid.** On the Voices tab, render a line at several α values per emotion with a fixed seed, each with its similarity, and pick the take that works. That stores a per-voice, per-emotion multiplier, so a plain `[angry]` tag lands on your pick and explicit intensities scale with it. Any cell can also be saved straight into the voice's emotion clip bank.
- **Backups.** System > Backup downloads one zip with every voice, emotion set and cast, the pronunciation dictionary, and config.yaml for reference. Restore merges it in, skipping existing items unless you tick overwrite, and never restores config.

### Roleplay casts

A cast is a named routing rule you use as a "voice" in any client. It has a main voice, an optional narrator, extra characters and a narration mode (narrator voice, main voice, or skip).

When roleplay splitting is on:

- `"quotes"` are dialogue
- `*asterisks*` are narration
- `Name: line` routes the line to a character

Unquoted text is narration when the message contains quotes and dialogue when it doesn't. You can override that per cast.

## Setup on Unraid

1. **GPU.** Run `nvidia-smi -L` and put the 3090's UUID in `NVIDIA_VISIBLE_DEVICES`. Inside the container that card shows up as `cuda:0`.
2. **Build and start.** With the Compose Manager plugin, or from a shell in this folder:
   ```
   docker compose up -d --build
   ```
   On start, voxlab checks the three Qwen3-TTS repos in `VOXLAB_MODELS_DIR` and pulls whatever is missing or out of date (see Model files below). The web UI is up while that runs, and the System tab shows progress.
3. Open `http://<unraid>:7860`, then go to the System tab and enter the URLs for llama.cpp (`http://IP:8080`) and faster-whisper (`tcp://IP:10300` for Wyoming, or `http://IP:PORT` for an OpenAI-style server). Everything stays on the default bridge network, and voxlab reaches the other containers through their published ports.

Without compose, the equivalent `docker run` is:

```
docker build -t voxlab .
docker run -d --name voxlab --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=GPU-xxxx \
  -p 7860:7860 -p 10220:10220 \
  -v /mnt/user/appdata/voxlab:/data -v /mnt/user/appdata/voxlab-models:/models voxlab
```

### Model files

The models are the Hugging Face safetensors repos, which are separate from any GGUFs you've given llama.cpp. Each one is mirrored to `<VOXLAB_MODELS_DIR>/<repo name>`, e.g. `/models/Qwen3-TTS-12Hz-1.7B-Base`, with a `.voxlab_revision.json` marker recording the commit it came from. On every start, and whenever you hit "Check for updates" on the System tab, each model goes through these steps:

1. The configured path is either a repo id (`Qwen/...`) or a local directory. A local directory is used as-is and never touched.
2. For repo ids, voxlab asks Hugging Face for the current commit of `models.revisions.<kind>` (default `main`) and compares it to the marker.
3. A missing or outdated copy is pulled with `snapshot_download`, which only fetches the files that changed.
4. If Hugging Face can't be reached and a local copy exists, it carries on with the local copy and shows `offline`.

`VOXLAB_MODEL_DOWNLOAD` (or `models.download` in the UI) picks the policy: `update` (the default), `missing` (download only when absent), or `never` (fully offline). The `hf` CLI is also installed in the image if you want to poke at things by hand, e.g. `docker exec -it voxlab hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir /models/Qwen3-TTS-12Hz-1.7B-Base`. The HF cache lives in `<VOXLAB_MODELS_DIR>/.hf`, and separator weights go in `<VOXLAB_MODELS_DIR>/separator`.

### Environment variables

| Variable | Default | What it does |
| --- | --- | --- |
| `VOXLAB_MODELS_DIR` | `/models` | where the model repos are mirrored and loaded from |
| `HF_TOKEN` / `VOXLAB_HF_TOKEN` | unset | Hugging Face token for downloads. Never written to config.yaml |
| `VOXLAB_MODEL_DOWNLOAD` | `update` | `update`, `missing` or `never` |
| `VOXLAB_LLM_URL` | unset | llama.cpp base URL. Locks the UI field if set |
| `VOXLAB_ASR_URL` | unset | `tcp://` for Wyoming faster-whisper, `http://` for OpenAI-style. Locks the UI field |
| `VOXLAB_DATA_DIR` | `/data` | voices, sets, casts, cache, config.yaml |
| `VOXLAB_PORT` / `VOXLAB_WYOMING_PORT` | `7860` / `10220` | listening ports |
| `VOXLAB_DEVICE` | `cuda:0` | torch device |
| `VOXLAB_FAKE_ENGINE` | `0` | CPU stand-in for UI work |

### Config

`/data/config.yaml` is written with defaults on the first start (see `config.example.yaml`). The System tab edits the common settings live and saves them back to the file. `VOXLAB_LLM_URL` and `VOXLAB_ASR_URL` exist if you'd rather pin the URLs in the container config, but a field set that way is locked in the UI. The other settings you're most likely to touch:

- `models.keep_resident` / `max_resident` / `idle_unload_seconds`: the VRAM policy. Base stays loaded, and at most two TTS models are resident at once.
- `models.attn_implementation`: `sdpa` by default. Use `flash_attention_2` only if you've installed flash-attn in the image.
- `llm.disable_thinking`: sends `chat_template_kwargs.enable_thinking=false` so Qwen3 skips its reasoning block.
- `asr.url`: the scheme picks the protocol. `tcp://` speaks Wyoming and `http(s)://` speaks the OpenAI transcription API. Leave it empty to disable ASR and type transcripts yourself.
- `emotions.emotions`: the instruct text used for each emotion in CustomVoice sets. Add rows to invent new emotions.
- `emotions.aliases`: maps words to an emotion and an intensity, e.g. `furious: [angry, 2.2]`.
- `synth.default_intensity`: the α used when a tag gives none. It's 1.5 by default; the paper swept 0 to 2.5.
- `models.revisions`: pin a model to a commit or branch, e.g. `{base: 1a2b3c4}`.

## Clients

**Home Assistant.** Go to Settings > Devices & services > Add integration > Wyoming Protocol, then enter the Unraid IP and port `10220`. Every voice and cast appears as a voice in the Assist pipeline. Streaming synthesis is supported, so speech starts after the first sentence. If you want emotional responses, tell your conversation agent's prompt it may use tags like `[happy]`. You can also set `wyoming.llm_tagging: true` to let qwen3-4b tag replies, which adds a small LLM round-trip before the first audio. Zeroconf discovery needs host networking, so it's off by default.

**SillyTavern and others.** Use an OpenAI-compatible TTS provider pointed at `http://<unraid>:7860/v1/audio/speech`, and give each character a voice or cast name. Model `voxlab-rp` forces roleplay splitting. The endpoint also accepts some optional extra fields:

- `emotion_set`
- `llm_tagging`
- `roleplay`
- `seed`
- `stream` (for `wav`/`pcm`)
- `instructions`: a single emotion word like `angry` becomes the default emotion; anything longer is passed to the tagger as context.

`GET /v1/audio/voices` lists the available names. I haven't checked how Marinara Engine configures TTS, so if it speaks OpenAI TTS it should work the same way.

**Mic recording** needs a secure origin, which means HTTPS or localhost. Over plain `http://unraid:7860` the browser won't expose the mic, so either proxy it through Nginx Proxy Manager with a certificate or upload files instead.

## Development

```
pip install -r requirements.txt pytest
VOXLAB_FAKE_ENGINE=1 VOXLAB_DATA_DIR=./data python -m app.main
python -m pytest tests
```

`VOXLAB_FAKE_ENGINE=1` swaps the GPU engine for a CPU stand-in that emits tones whose pitch follows the x-vector, so every UI flow works without a GPU. The test suite runs the whole API, the OpenAI endpoint and a streaming Wyoming round-trip against it.

## Status and known unknowns

The GPU path is written against the `qwen_tts` 0.1.1 source (`create_voice_clone_prompt`, `generate_voice_clone` with prebuilt `VoiceClonePromptItem`s, `extract_speaker_embedding`), but it was built without a GPU and hasn't run on real models yet. Check these first:

- **First clone.** If `generate_voice_clone` complains about tensor devices or dtypes when given a prebuilt prompt, the fix belongs in `QwenEngine.synth_clone`.
- **Emotion α range.** The paper's best α varied by emotion. The CustomVoice set is a guess at a self-contained substitute for ESD and may need different α values, or may not work at all. ESD is the known-good baseline.
- **Blends and prosody swap** are vector math with no quality guarantee. Blends between similar voices should behave better than blends across gender.
- **VRAM.** Base, CustomVoice, the 4B LLM and the embedding model on one 24 GB card is my estimate. Watch the System tab while you compute a CustomVoice set, since that's the peak (Base plus CustomVoice both resident).
- **Download size.** My rough guess is 4 to 5 GB per repo, speech tokenizer included. I didn't check the actual file sizes, so leave some headroom on the volume.
- **Dependencies** were resolved for Python 3.13, the same version as the image and the test suite. Two packages build from source: `sox`, which is pure Python, and `diffq`, which has a C extension and comes in via `audio-separator`. The Dockerfile installs a compiler for that one step and removes it afterwards. If the separator ever causes trouble, `separator.enabled: false` turns it off without touching anything else.
