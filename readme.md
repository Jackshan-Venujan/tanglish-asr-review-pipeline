# Tanglish ASR review pipeline

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Turns a parquet speech dataset into a **human-reviewed Tamil / Tanglish transcript dataset**:

```
source parquet → WAV + JSON → Parakeet Tamil Kili transcript (GPU) → LLM clean-up → Label Studio review → final parquet
```

- **ASR:** [shrirajh/parakeet-tamil-kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) (NeMo, Parakeet TDT 0.6B fine-tuned for Tamil)
- **LLM clean-up:** writes English words that the ASR put in Tamil script in English, fixes clear Tamil spelling
  mistakes and adds punctuation (Gemini, Groq or a local Ollama model, with automatic fallback)
- **Review:** Label Studio, every clip listened to and corrected by a person
- **Output:** parquet files ready for Hugging Face, plus a NeMo training manifest

Also included: a **live microphone transcriber** using the same model.

## Why this project

Good speech datasets for **Tamil–English code-switched speech (Tanglish)** are rare, and transcribing audio by hand
from scratch is slow. This project makes it faster: a Tamil ASR model writes a first draft, an LLM fixes the typical
problems (English words written in Tamil script, spelling, punctuation), and a person only has to **check and
correct** each clip instead of typing it. The result is a human-verified Tanglish speech dataset for training and
evaluating speech-recognition models.

Why each part is there:

| Part | Problem it solves |
|---|---|
| Parakeet Tamil Kili (ASR) | typing every clip from scratch is the slowest part of building a dataset |
| LLM clean-up | the ASR writes English words in Tamil script (ஸோ instead of *so*) and leaves out punctuation - the reviewer would otherwise fix this in almost every clip |
| Label Studio review | ASR and LLM both make mistakes; a dataset for training must be checked by a person |
| Final parquet build | a fixed, documented format (columns, file names, sizes) that can be uploaded to Hugging Face as it is |

## How it works – the pipeline

One source parquet file goes through these steps. Every step reads and adds to the same metadata JSON
(`data/metadata/<parquet>.json`), so any step can be re-run, and an interrupted step just continues.

| # | Step | Command | Done by | Input → output |
|---|---|---|---|---|
| 1 | **Extract** | `python pipeline.py extract` | CPU | source parquet → one WAV per row (16 kHz mono) + metadata JSON |
| 2 | **Transcribe** | `python pipeline.py transcribe` | GPU (Parakeet) | WAV → raw transcript |
| 3 | **LLM fix** | `python pipeline.py fix` | LLM (Gemini → Groq → local Ollama fallback) | raw transcript → cleaned transcript (checked; falls back to raw if the LLM changed too much) |
| 4 | **Import file** | `python pipeline.py labelstudio` | CPU | metadata → Label Studio tasks, pre-filled with the cleaned text |
| 5 | **Review** | in Label Studio | **a person** | listen, correct, mark correct / corrected / reject |
| 6 | **Export** | Label Studio → Export → JSON | a person | reviews → export file in `data/labelstudio_export/` |
| 7 | **Build dataset** | `python pipeline.py dataset` | CPU | export → final parquet files (2 per source) + NeMo manifest |
| 8 | **Upload** | `hf upload …` | a person | parquet files → Hugging Face dataset repo |

`python pipeline.py` with no stage runs steps 1–4 in one go. Steps 5–8 need a person.

## Step by step: one source file from start to finish

Each stage below processes one source file. Replace `<file>` with its name without `.parquet`, for example
`mydata-00001-of-00097`. If you leave out `--parquet`, the stage runs on every parquet in `data/input_parquet/`.
When a stage finishes, check its log line (counts, hours of audio, file sizes) before going to the next one.

### Stage 0 – Set up the session

```bash
cd ~/projects/Parakeet_Tamil_Kili
source parakeet-tamil-kili/.venv/bin/activate
cp /path/to/<file>.parquet data/input_parquet/
```

- **What it does:** opens the project, activates the environment (LLM keys are read from `.env` automatically)
  and puts the source file where the pipeline looks for it.
- **Check:** `ls data/input_parquet/` lists the file.

### Stage 1 – Extract the audio

```bash
python pipeline.py extract --parquet data/input_parquet/<file>.parquet
```

- **What it does:** writes one WAV per row (16 kHz mono) and creates the metadata JSON that every later stage
  reads and updates.
- **Output:** `data/audio/<file>/<id>.wav` and `data/metadata/<file>.json`.
- **Check:** the number of clips in the log matches the rows in the parquet.

### Stage 2 – Transcribe with Parakeet

```bash
python pipeline.py transcribe --parquet data/input_parquet/<file>.parquet
```

- **What it does:** runs the Parakeet Tamil model on the GPU and stores the raw transcript of each clip.
- **Output:** the `transcript` field in `data/metadata/<file>.json`.
- **Check:** the log reports no clips left without a transcript. Lower `--batch-size` if the GPU runs out of
  memory.

### Stage 3 – Clean up with the LLM

```bash
python pipeline.py fix --parquet data/input_parquet/<file>.parquet
```

- **What it does:** sends the raw transcripts to the LLM, which writes English words in English and fixes
  Tamil spelling and punctuation. Each answer is checked; one that changed too much is not used. See
  [LLM fallback chain](#llm-fallback-chain) for how the model is chosen.
- **Output:** `fixed_transcript` and `fix_status` (`ok` / `fallback` / `error`) in `data/metadata/<file>.json`.
- **Check:** the `fix status` line in the log. Clips marked `error` are retried when you run the stage again;
  clips marked `fallback` start from the raw text in Label Studio.

### Stage 4 – Build the Label Studio import file

```bash
python pipeline.py labelstudio --parquet data/input_parquet/<file>.parquet
```

- **What it does:** turns the metadata into Label Studio tasks, each pre-filled with the cleaned text (or the
  raw text where the LLM fell back). Clips already reviewed are left out.
- **Output:** `data/labelstudio_import/tanglish-dataset_<file>.json` - the file you upload to Label Studio.
  From Windows it is at `\\wsl.localhost\Ubuntu\home\<user>\projects\Parakeet_Tamil_Kili\data\labelstudio_import\`.
- **Check:** the log line `N Label Studio tasks, M pre-filled with the LLM text`.

### Stage 5 – Review in Label Studio

```bash
bash labelstudio/start_labelstudio.sh          # in a second terminal; then open http://localhost:8080
```

- **What it does:** you listen to every clip, correct the text and mark it **correct / corrected / reject**.
- **Set up the project once:** create a project, paste `labelstudio/label_config.xml` as the labeling
  interface, add the local-files storage and import the file from stage 4. The exact clicks are in
  [Label Studio review](#label-studio-review).
- **Tip:** filter the `llm` column on `fallback` and `error` to find the clips that start from the raw text.

### Stage 6 – Export the review

- **What it does:** in the project, **Export → JSON**, then save the file into `data/labelstudio_export/`
  (Label Studio also keeps a copy in `~/.local/share/label-studio/export/`).
- **Output:** `data/labelstudio_export/project-<n>-at-<date>.json`.
- **Check:** you can export part-way through the review; unreviewed clips are simply left out of the dataset.

### Stage 7 – Build the dataset

```bash
python pipeline.py dataset --parquet data/input_parquet/<file>.parquet
python pipeline.py dataset --parquet data/input_parquet/<file>.parquet --export data/labelstudio_export/<export>.json
```

- **What it does:** copies the reviewed text back into the metadata JSON and builds the final dataset from the
  kept clips. Without `--export` it uses the newest file in `data/labelstudio_export/`.
- **Output:** 2 parquet files in `data/dataset/` (see [Final dataset](#final-dataset) for the names), a NeMo
  manifest in `data/dataset/<file>/manifest.jsonl` and a summary in `data/dataset/summary.json`.
- **Check:** the log line `N reviews applied, M tasks not reviewed yet`, and the clip counts in `summary.json`.

### Stage 8 – Upload to Hugging Face

- **What it does:** uploads the parquet files to the dataset repo. The commands are in
  [Final dataset](#final-dataset). Never upload `manifest.jsonl`: it contains local paths.

**Shortcut:** `python pipeline.py --parquet data/input_parquet/<file>.parquet` runs stages 1–4 in one go.

## Results so far

First source file: **2,000 clips** reviewed, **1,999 kept (6.17 hours)** - 444 correct as pre-filled,
1,555 corrected, 1 rejected. Output: 2 parquet files of about 338 MB each.

## Requirements

- Windows 11 with **WSL2 (Ubuntu)**, or Linux. NeMo does not run on native Windows.
- **NVIDIA GPU** with a CUDA driver (tested on an RTX 3050 6 GB, bf16). In WSL2, `nvidia-smi` must work.
- **~10 GB disk** for the model environment, plus room for your audio.
- Keep the project on the Linux filesystem (`~/...`), not under `/mnt/c` - reading from `/mnt/c` is much slower.

All Python packages are listed in **[requirements.txt](requirements.txt)**, with the tested versions.
Two Python environments are used:

| Environment | Used for | What is in it |
|---|---|---|
| `parakeet-tamil-kili/.venv` (the "kili venv") | **every pipeline stage** and the live transcriber | torch 2.8 (CUDA 12.8), NeMo 3.0, `kili`, + `requirements.txt` |
| `~/venvs/labelstudio` | Label Studio only | `label-studio==1.23.2`, `sentry-sdk==2.77.0` (they clash with NeMo, so kept apart) |

## Setup (once)

```bash
# 1. this project
git clone <this repo url> ~/projects/Parakeet_Tamil_Kili
cd ~/projects/Parakeet_Tamil_Kili

# 2. the model's repo -> the kili venv (torch, NeMo, kili). Needs uv: https://docs.astral.sh/uv/
git clone https://github.com/shrirajh/parakeet-tamil-kili.git
(cd parakeet-tamil-kili && uv sync)
source parakeet-tamil-kili/.venv/bin/activate
uv pip install -r requirements.txt

# 3. Label Studio in its own venv
python3 -m venv ~/venvs/labelstudio
~/venvs/labelstudio/bin/pip install "label-studio==1.23.2" "sentry-sdk==2.77.0"

# 4. LLM keys for the fix stage: copy the template and put your keys in it
cp .env.example .env          # then edit .env:  GEMINI_API_KEY=...  GROQ_API_KEY=...
#    local last-resort fallback: install Ollama (https://ollama.com) and `ollama pull qwen3.5:4b`
#    the order is set in config.yaml -> codeswitch.chain

# 5. check everything
python check_env.py           # packages, GPU, model, input files (read-only)
```

The model (~2.5 GB) downloads automatically from Hugging Face on the first transcribe run (into `~/.cache/huggingface`).

## Every session

```bash
cd ~/projects/Parakeet_Tamil_Kili
source parakeet-tamil-kili/.venv/bin/activate     # LLM keys come from .env automatically

# in a second terminal, when reviewing:
bash ~/projects/Parakeet_Tamil_Kili/labelstudio/start_labelstudio.sh      # then open http://localhost:8080
```

## Flow

```
data/input_parquet/*.parquet                     your source parquet files (copied into the project)
        │
        │  1. extract      modules/extract_parquet.py
        ▼
data/audio/<parquet>/<id>.wav                    16 kHz mono PCM-16
data/metadata/<parquet>.json                     one record per row: id, audio_path, duration_sec,
        │                                        metadata{all source columns}, transcript: null
        │  2. transcribe   modules/transcribe.py  (GPU, bf16, resumable)
        ▼
data/metadata/<parquet>.json                     + transcript, transcript_model   (same file, updated in place)
        │
        │  3. fix          modules/codeswitch.py + prompts/codeswitch.txt  (LLM, resumable)
        ▼
data/metadata/<parquet>.json                     + fixed_transcript, fix_status (ok / fallback / error), fix_note
        │
        │  4. labelstudio  modules/labelstudio.py
        ▼
data/labelstudio_import/tanglish-dataset_<parquet>.json   tasks pre-filled with the LLM text (raw text shown alongside);
        │                                        clips already reviewed are left out
        │  manual review in Label Studio  →  Export JSON
        ▼
data/labelstudio_export/<export>.json
        │
        │  5. dataset      modules/build_dataset.py
        ▼
data/metadata/<parquet>.json                     + reviewed_transcript, review_status, reviewer, reviewed_at
data/dataset/<prefix>-NNNNNN-of-TTTTTT.parquet   final dataset (see "Final dataset")
data/dataset/<parquet>/manifest.jsonl            NeMo training manifest (local paths - do not publish)
data/dataset/summary.json
```

Everything under `data/` is git-ignored.

## Run

```bash
# add a source file: copy it into the project (Linux filesystem). Name pattern: <prefix>-NNNNN-of-NNNNN.parquet
cp /path/to/mydata-00000-of-00097.parquet data/input_parquet/

python pipeline.py --limit 16      # quick test on 16 clips
python pipeline.py                 # stages 1-4 on every parquet in data/input_parquet
python pipeline.py transcribe      # or one stage: extract | transcribe | fix | labelstudio | dataset
```

Re-running is safe: WAVs that exist are kept, finished records are skipped, and transcripts / reviews are never
lost. Ctrl+C saves progress; run the same command to continue. `--overwrite` redoes the work and `--batch-size N`
overrides the config (a CUDA out-of-memory error halves the batch automatically).

The source columns used (id, audio, metadata) are set in `config.yaml` (`extract`, `dataset.columns`) - change them
for a dataset with other column names.

## LLM clean-up (stage 3, `fix`)

The LLM rewrites every English-origin word written in Tamil script in English (ஸோ → so, பஸ்ல → bus-ல), fixes clear
Tamil spelling mistakes (spoken Tamil is kept) and adds punctuation. It must not translate, add, drop or reorder
words. Answers that fail the checks (word count, length, English words kept, script) fall back to the raw text
(`fix_status: fallback`, the rejected text in `fix_candidate`), so review starts from the raw text there.

```bash
python pipeline.py fix --limit 30                # try 30 clips; look at fixed_transcript in data/metadata/*.json
python pipeline.py fix                           # all clips; resumable, errors are retried on the next run
python pipeline.py fix --backend groq            # one backend only, no fallback
python pipeline.py fix --eval                    # score raw vs LLM text against clips already reviewed (first backend)
python pipeline.py fix --eval --backend ollama   # same with the local model
```

- Behaviour: edit `prompts/codeswitch.txt` (no code change). Models and order: `config.yaml → codeswitch`.
- `--eval` leaves the metadata alone and writes `data/eval/codeswitch_<parquet>_<model>.csv` (raw / LLM / reviewed).
- Gemini free tier: requests are rate-limited, and Google may use the text you send. Use Ollama to keep data local.

### LLM fallback chain

Free LLM APIs run out of daily quota and are often overloaded (HTTP 503) or slow (timeouts). The fix stage therefore
uses a **chain of models in order of preference** and moves down it when a model fails. It **stays on the model that
works** and only re-checks a preferred model now and then, with one quick request, so a busy model does not slow down
every batch.

The chain is `config.yaml → codeswitch.chain` (default `[gemini, groq, ollama]`). A provider can list several models
(`gemini: models: [...]`); each model has its own daily quota, so each one is a separate step:

```
gemini-3.8-flash → gemini-4-hydrogen → gemini-3.6-flash → groq qwen3.8-27b → ollama qwen3.5:4b (local)
   preferred                                                                    last resort
```

A provider without a key in `.env` is left out of the chain (with a message). `fix_model` in the metadata records
which model answered each clip.

**How each batch picks a model**

1. **Re-check preferred models.** A model earlier in the chain than the current one whose cooldown is over gets
   **one quick request, no retries**. It answers → the run switches back to it. It fails → another cooldown.
2. **The current model** (the one that answered the previous batch), with its normal retries.
3. **The models after it**, in chain order.
4. **Last resort:** if every remaining model is cooling down, they are all tried anyway, with full retries.

Models whose daily quota is used up are never tried again in this run.

**What happens on each error**

| Error | Retries | Then |
|---|---|---|
| HTTP 429, per-minute limit | `retries` (waits for `Retry-After`, else 5 s, 10 s, 20 s …) | cooldown; the next model answers this batch |
| HTTP 500 / 502 / 503 / 504, timeout, network error | `busy_retries` while another model is left; the last model in line uses `retries` | cooldown; the next model answers this batch |
| HTTP 429, daily quota (Gemini `PerDay`, Groq `per day`, or `Retry-After` > 5 min) | none | model skipped for the rest of the run |
| "Request too large" (Groq free tier) / HTTP 413 | none | batch split in half for the same model (again if needed); a single clip still too large goes to the next model |
| No valid JSON in the answer | none | the next model answers this batch (no cooldown) |
| Bad key, unknown model (other 4xx) | none | **the run stops** - fix `config.yaml` / `.env` |
| Every model out of daily quota, or 3 batches in a row failed on all models | - | **the run stops**; finished clips are saved, run the same command later |

**Settings** (`config.yaml → codeswitch`; per model inside `models:` overrides the provider value)

| Setting | Default | Meaning |
|---|---|---|
| `chain` | `[gemini, groq, ollama]` | providers, in order of preference |
| `<provider>.models` | - | that provider's models, in order of preference |
| `retries` | 5 (Gemini models: 3, Ollama: 1) | retries on a per-minute 429; also on 5xx / timeouts for the last model in line |
| `busy_retries` | 1 | retries on 5xx / timeouts while another model is left to fall back on |
| `cooldown_sec` | 900 (15 min) | how long a failed model is skipped before it is re-checked |
| `timeout_sec` | 180 (Gemini models: 60, Ollama: 600) | time limit for one request |
| `min_interval_sec` | per provider (Gemini 6.5, Groq 2.5) | minimum gap between two requests to the same model (free-tier rate limits) |

**Reading the log**

| Log line | Meaning |
|---|---|
| `LLM chain: a -> b -> c` | the chain for this run, printed at the start |
| `<model>: HTTP 503, waiting 5 s (...)` | a retry on the same model |
| `<model>: unavailable (...) - not tried again for 15 min` | the model failed this batch and is on cooldown |
| `now using <model>` | a later model answered; following batches start with it |
| `<model>: still unavailable (...) - not tried again for 15 min` | the quick re-check of a preferred model failed |
| `back to <model>` | the quick re-check succeeded; the run uses the preferred model again |
| `<model>: daily quota used up - skipped for the rest of this run` | the model is out of quota until the next run |

Cooldowns and used-up quotas are kept **only for the current run**. A new run starts again at the first model in
the chain; if that model is still out of quota, the first batch finds out again and moves on.

`--backend <name>` uses a single provider (its models still fall back to each other).

## Label Studio review

1. Start it: `bash labelstudio/start_labelstudio.sh`, open http://localhost:8080 (from Windows too).
2. Create a project → **Settings → Labeling Interface → Code**: paste `labelstudio/label_config.xml`.
3. **Settings → Cloud Storage → Add Source Storage → Local files**, absolute path `<project>/data/audio`
   (the script prints it). Save it; don't sync - tasks come from the import file.
4. **Settings → Annotation → "Use predictions to prelabel tasks"** on.
5. **Import** → `data/labelstudio_import/tanglish-dataset_<parquet>.json` (the prefix is
   `config.yaml → labelstudio.task_file_prefix`; Label Studio names the project after this file).
6. Per clip: listen (Space), fix the text, pick **correct / corrected / reject** (1 / 2 / 3), Submit (Ctrl+Enter).
7. **Export → JSON**. Copy the file into `data/labelstudio_export/` (Label Studio also keeps a copy in
   `~/.local/share/label-studio/export/`), then run `python pipeline.py dataset`.

You can export and rebuild as often as you like while the review is in progress. Rejected and unreviewed clips
are not put in the dataset.

**What the reviewer sees.** The task screen (`labelstudio/label_config.xml`): clip details line, audio player,
raw Parakeet output (read-only), the **Transcript** box (pre-filled with the LLM text - the only place you edit),
and correct / corrected / reject.

The task list (Data Manager) has one column per field of the task's `data` (`modules/labelstudio.py`); pick them
with **Columns**:

| Column | Content |
|---|---|
| `llm_transcript` | the pre-filled text (LLM text, or raw text where the LLM fell back) - to read and search in the table; edits go in the Transcript box |
| `auto_transcript` | raw Parakeet output |
| `llm` | LLM result: ok / fallback / error / not run |
| `file_name`, `duration`, `category`, `start_time`, `end_time`, `tamil_prob` | from the source parquet (fields the source has no data for are left out) |
| `record_id`, `audio`, `info` | clip id (links the review back to the metadata), audio URL, the clip details line |

**Re-importing a rebuilt tasks file** into the same project adds every clip again. Export and run
`python pipeline.py dataset` first (reviewed clips are then left out of the rebuilt file), then
in the task list tick the header checkbox (selects all tasks) → **Tasks → Delete tasks**, then import. Don't use
Delete Project: it also removes the labeling interface, storage and prelabel settings.

## Final dataset

`python pipeline.py dataset` (newest export) or `python pipeline.py dataset --export data/labelstudio_export/<file>.json`

**Files.** Each source file `<prefix>-NNNNN-of-TTTTT.parquet` becomes exactly 2 parts of about equal size, numbered as
one series over all sources with 6 digits:

```
mydata-00000-of-00097  ->  mydata-000000-of-000194.parquet, mydata-000001-of-000194.parquet
mydata-00001-of-00097  ->  mydata-000002-of-000194.parquet, mydata-000003-of-000194.parquet
```

Each build replaces only that source's own parts. The build stops (nothing written) if a part would exceed
`dataset.max_parquet_mb` (400 MB); raise `dataset.parts_per_file` if that happens.

**Columns**, in this order (`config.yaml → dataset.columns`):

| # | Column | Content |
|---|---|---|
| 1 | `original_filename` | from the source |
| 2 | `language_style` | from the source |
| 3 | `audio` | WAV bytes + file name, 16 kHz mono (loads as `Audio` in `datasets`) |
| 4 | `tanglish_transcript` | **the final reviewed transcript** |
| 5–6 | `start_sec`, `end_sec` | from the source |
| 7 | `duration` | clip length in seconds |
| 8–10 | `tanglish_score`, `acoustic_ta_prob`, `acoustic_en_prob` | from the source |
| 11–12 | `segment_id`, `conversation_id` | from the source |

The raw ASR text, the LLM text and the review status stay in `data/metadata/*.json` only. Each parquet file also
carries hidden file metadata `created_by` (`config.yaml → dataset.created_by`):

```bash
python -c "import pyarrow.parquet as pq; print(pq.read_schema('data/dataset/<file>.parquet').metadata[b'created_by'].decode())"
```

**Upload to Hugging Face** - only the parquet files (and the dataset card `README.md`), never `manifest.jsonl`
(it contains local paths):

```bash
pip install -U "huggingface_hub[hf_xet]" && hf auth login        # once, with a WRITE token
cd data/dataset && hf upload <user>/<repo> . . --repo-type dataset --include "*.parquet"
```

## Live transcriber

`live/server.py` (GPU) + `live/index.html` (opened in the browser, records the microphone).

```bash
python live/server.py              # wait for "open http://localhost:8765", then open that in Chrome / Edge
```

Press **Start**, allow the microphone, speak; text appears about 2-4 s behind your voice. **Stop** finishes the last
words and saves the session to `live/transcripts/<date-time>.txt` (git-ignored). Ctrl+C stops the server.

Every 2 s chunk is encoded with 10 s of past and 2 s of future audio and decoded once, so shown text never changes.
Chunking costs some accuracy against the offline pipeline (12.7 % of words differ on 16 test clips). Larger windows
are closer to offline but slower to appear: `--chunk 3 --right 3` (9.8 %), `--chunk 4 --right 4` (8.2 %).
The model needs ~1.5 min to load and about 1.5-2 GB of GPU memory (bf16); don't run it at the same time as the
transcribe stage on a 6 GB GPU.

## Project files

| File | Role |
|---|---|
| `pipeline.py` | entry point; runs the stages |
| `config.yaml` | paths, model, LLM, dataset columns, Label Studio document root |
| `requirements.txt` | Python packages and environment setup |
| `LICENSE`, `NOTICE` | Apache-2.0 licence text; copyright and third-party notices |
| `.env.example` | template for `.env` (API key; `.env` itself is git-ignored) |
| `check_env.py` | read-only environment check (`--load-model` also test-loads the model on the GPU) |
| `modules/config.py` | loads config.yaml, resolves paths |
| `modules/jsonio.py` | UTF-8, atomic JSON read / write |
| `modules/extract_parquet.py` | stage 1 – extract |
| `modules/transcribe.py` | stage 2 – transcribe |
| `modules/codeswitch.py` | stage 3 – LLM clean-up and `--eval` |
| `prompts/codeswitch.txt` | the LLM instructions and examples |
| `modules/labelstudio.py` | stage 4 – Label Studio import file |
| `modules/build_dataset.py` | stage 5 – final dataset |
| `labelstudio/label_config.xml` | Label Studio labeling interface |
| `labelstudio/start_labelstudio.sh` | starts Label Studio with local file serving |
| `live/server.py`, `live/index.html` | live microphone transcriber |

## Licence

Copyright 2026 G.S.Jackshan Venujan. The code in this repository is licensed under the
**[Apache License 2.0](LICENSE)** - you may use, change and share it, including commercially, as long as you keep
the licence and copyright notice ([NOTICE](NOTICE)) and mark files you changed.

**Third-party parts keep their own licences.** They are not included in this repository; you install or download
them yourself:

| Component | Licence |
|---|---|
| [parakeet-tamil-kili](https://github.com/shrirajh/parakeet-tamil-kili) code (`kili`) | Apache-2.0 |
| [shrirajh/parakeet-tamil-kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) model weights | CC BY-SA 4.0 |
| [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) | Apache-2.0 |
| [Label Studio](https://github.com/HumanSignal/label-studio) | Apache-2.0 |
| Google Gemini API (optional) | Google's terms of service; your own API key |
| Ollama / Gemma (optional) | their own licences and terms of use |

**Datasets you build with this pipeline** are not covered by this licence: their licence depends on the source
audio you put in. Check that your source data allows what you plan to do (for example publishing on Hugging Face).

## Credits

ASR model and inference code: [shrirajh/parakeet-tamil-kili](https://github.com/shrirajh/parakeet-tamil-kili).
This repository contains only the pipeline around it.
