# Tanglish ASR review pipeline

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Turns a parquet speech dataset into a **human-reviewed Tamil / Tanglish transcript dataset**:

```
download → WAV + JSON → Parakeet Tamil Kili transcript (GPU) → LLM clean-up → Label Studio review → final parquet
```

- **ASR:** [shrirajh/parakeet-tamil-kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) (NeMo, Parakeet TDT 0.6B fine-tuned for Tamil)
- **LLM clean-up:** writes English words that the ASR put in Tamil script in English, fixes clear Tamil spelling
  mistakes and adds punctuation (Gemini, DeepSeek, Groq, or a local Gemma / Ollama model, with automatic fallback)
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

One source parquet file goes through these stages. From stage 1 on, every stage reads and adds to the same metadata JSON
(`data/metadata/<parquet>.json`), so any stage can be re-run, and an interrupted stage just continues.

| Stage | Step | Command | Done by | Input → output |
|---|---|---|---|---|
| 0 | **Download** | `python pipeline.py download` | CPU | next source parquet from Hugging Face → `data/input_parquet/` |
| 1 | **Extract** | `python pipeline.py extract` | CPU | source parquet → one WAV per row (16 kHz mono) + metadata JSON |
| 2 | **Transcribe** | `python pipeline.py transcribe` | GPU (Parakeet) | WAV → raw transcript |
| 3 | **LLM fix** | `python pipeline.py fix` | LLM (Gemini → DeepSeek → Groq → local Gemma → local Ollama) | raw transcript → cleaned transcript (checked; falls back to raw if the LLM changed too much) |
| 4 | **Import file** | `python pipeline.py labelstudio` | CPU | metadata → Label Studio tasks, pre-filled with the cleaned text |
| 5 | **Review** | in Label Studio | **a person** | listen, correct, mark correct / corrected / reject |
| 6 | **Export** | Label Studio → Export → JSON | a person | reviews → export file in `data/labelstudio_export/` |
| 7 | **Build dataset** | `python pipeline.py dataset` | CPU | export → final parquet files (2 per source) + NeMo manifest |
| 8 | **Upload** | `hf upload …` | a person | parquet files → Hugging Face dataset repo |

Stages 5–8 need a person. The same stage numbers are used everywhere in this file.

### Which command to run

| Command | Stages | Use it to |
|---|---|---|
| `python pipeline.py next` | 0–4 | **start the next source file**: downloads one file, then prepares it for review |
| `python pipeline.py --parquet data/input_parquet/<file>.parquet` | 1–4 | **continue an interrupted file** (finished work is skipped) |
| `python pipeline.py download` | 0 | only download the next file |
| `python pipeline.py <stage> --parquet …` | one | run one stage: `extract`, `transcribe`, `fix`, `labelstudio` or `dataset` |
| `python pipeline.py` | 1–4 | run on **every** parquet in `data/input_parquet/` |

### Routine for each source file

One source file at a time, whenever you want the next one:

1. `python pipeline.py next` - downloads one file and runs stages 1–4 on it, then stops.
2. If it stopped part-way (LLM quota, Ctrl+C), continue **that file** with `--parquet` as in the table. Don't run
   `next` again: once the download is finished, `next` moves on to the following file.
3. Review in Label Studio and export the result (stages 5–6).
4. `python pipeline.py dataset --parquet data/input_parquet/<file>.parquet` (stage 7).
5. Upload the new parquet files (stage 8).

## Step by step: one source file from start to finish

Each stage below processes one source file. Replace `<file>` with its name without `.parquet`, for example
`zhagaram_train-00004-of-00097`. If you leave out `--parquet`, the stage runs on every parquet in
`data/input_parquet/`. When a stage finishes, check its log line (counts, hours of audio, file sizes) before going to
the next one.

### Before you start

```bash
cd ~/projects/Parakeet_Tamil_Kili                  # your project folder
source parakeet-tamil-kili/.venv/bin/activate
```

Do this in every new terminal. Keys and tokens are read from `.env` automatically.

### Stage 0 – Download the next source file

```bash
python pipeline.py download                        # only download
python pipeline.py next                            # or: download, then stages 1-4 on that file
```

- **What it does:** downloads **one** file per run from
  [zhagaramlabs/tamil-conversational-speech](https://huggingface.co/datasets/zhagaramlabs/tamil-conversational-speech)
  (`data/tanglish/`, about 700 MB each).
- **Output:** `data/input_parquet/zhagaram_train-NNNNN-of-00097.parquet`.
- **Access (once):** the dataset is gated. Accept its terms on its Hugging Face page, then put a token of that same
  account in `.env` as `HF_TOKEN=hf_...` (a fine-grained token needs read access to gated repos).
- **Which file is next:** `data/download_state.json` remembers the last finished file and each run takes the next
  number. The first run takes `start_index` (`00004`); the last file is `00096`, because the series starts at `00000`.
  A failed download is tried again on the next run. To jump, edit `last_index` (the next run takes `last_index` + 1).
- **Settings:** `config.yaml → download` (repo, file names, first file).
- **Your own file instead:** `cp /path/to/<prefix>-NNNNN-of-NNNNN.parquet data/input_parquet/`.
- **Check:** `ls -lh data/input_parquet/` lists the file.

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
python pipeline.py fix --parquet data/input_parquet/<file>.parquet                    # whole model chain
python pipeline.py fix --parquet data/input_parquet/<file>.parquet --backend gemma    # or one model, e.g. local Gemma
```

- **What it does:** sends the raw transcripts to the LLM, which writes English words in English and fixes
  Tamil spelling and punctuation. Each answer is checked; one that changed too much is not used. See
  [LLM clean-up](#llm-clean-up-stage-3-fix) for each model, batch size and thinking, and
  [LLM fallback chain](#llm-fallback-chain) for how the model is chosen.
- **Local Gemma:** start `../venvs/gemma/bin/python gemma_server.py` in a second terminal first
  ([Local Gemma](#local-gemma-gemma_serverpy)).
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
# second terminal (or tmux): start Label Studio, then open http://localhost:8090
PORT=8090 LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh
# first terminal: create the project and import the tasks of this file
python3 labelstudio/ls_upload.py <part>            # e.g. 00004; no argument = every import file
```

- **What it does:** you listen to every clip, correct the text and mark it **correct / corrected / reject**.
- **Project setup:** `ls_upload.py` does all of it (labeling interface, audio storage, tasks, pre-filled text). It needs
  `LABEL_STUDIO_TOKEN` and `LABEL_STUDIO_URL=http://localhost:8090` in `.env`. To do it by hand, see
  [Label Studio review](#label-studio-review).
- **Tip:** filter the `llm` column on `fallback` and `error` to find the clips that start from the raw text.

### Stage 6 – Export the review

In the project: **Export → JSON**. If the browser runs on your laptop and the project on a server (HPC), copy the file
over **from the laptop** (Windows PowerShell, not the VS Code terminal):

```powershell
scp -C "C:\Users\<you>\Downloads\<export>.json" <ssh-host>:<project folder>/data/labelstudio_export/
```

- **`<ssh-host>`:** the `Host` name in the laptop's `~/.ssh/config`, the same one VS Code uses.
- **Output:** `data/labelstudio_export/project-<n>-at-<date>.json`.
- **Check:** `ls -lt data/labelstudio_export/` shows the new file on top. You can export part-way through the review;
  unreviewed clips are simply left out of the dataset.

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

```bash
set -a; source .env; set +a                        # gives HF_TOKEN to the hf command (it does not read .env itself)
hf auth whoami                                     # shows your account
hf upload <user>/<repo> data/dataset . --repo-type dataset --include "tanglish_train-*.parquet"
```

- **What it does:** uploads the final parquet files to the top level of the dataset repo (replace `.` with a folder
  name to put them there). Files with the same name are replaced. For a second repo, run it again with that name.
- **Token:** `HF_TOKEN` needs **write** access to the repo.
- **Never upload** `manifest.jsonl`: it contains local paths. The `--include` above leaves it out.
- **Check:** the files are listed on the repo's **Files** tab.

## Results so far

First source file: **2,000 clips** reviewed, **1,999 kept (6.17 hours)** - 444 correct as pre-filled,
1,555 corrected, 1 rejected. Output: 2 parquet files of about 338 MB each.

## Requirements

- Windows 11 with **WSL2 (Ubuntu)**, or Linux. NeMo does not run on native Windows.
- **NVIDIA GPU** with a CUDA driver (tested on an RTX 3050 6 GB and an RTX 5090 32 GB, bf16). In WSL2, `nvidia-smi`
  must work. The optional local **Gemma 4 12B** needs a GPU with ~24 GB free.
- **~10 GB disk** for the model environment, plus room for your audio.
- Keep the project on the Linux filesystem (`~/...`), not under `/mnt/c` - reading from `/mnt/c` is much slower.

All Python packages are listed in **[requirements.txt](requirements.txt)**, with the tested versions.
Three Python environments are used:

| Environment | Used for | What is in it |
|---|---|---|
| `parakeet-tamil-kili/.venv` (the "kili venv") | **every pipeline stage** and the live transcriber | torch 2.8 (CUDA 12.8), NeMo 3.0, `kili`, + `requirements.txt` |
| `../venvs/labelstudio` | Label Studio only | `label-studio==1.23.2`, `sentry-sdk==2.77.0` (they clash with NeMo, so kept apart) |
| `../venvs/gemma` (optional) | `gemma_server.py` only (local Gemma 4 12B) | torch 2.8 (CUDA 12.8), `transformers==5.27.1`, `accelerate` (Gemma 4 needs a newer transformers than NeMo allows) |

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

# 3. Label Studio in its own venv, next to the project (like ../venvs/gemma)
uv venv ../venvs/labelstudio --python 3.12           # Python 3.12 via uv (not the system python3)
uv pip install --python ../venvs/labelstudio/bin/python "label-studio==1.23.2" "sentry-sdk==2.77.0"

# 4. keys and tokens: copy the template and put yours in it
cp .env.example .env          # then edit .env:  GEMINI_API_KEY=...  ORCAROUTER_API_KEY=...  GROQ_API_KEY=...
#    an LLM provider without a key is simply left out; the order is set in config.yaml -> codeswitch.chain
#    HF_TOKEN=hf_...  Hugging Face token for the download (accept the source dataset's terms first, see stage 0)

# 5. (optional) local Gemma 4 12B in its own venv - the kili venv's transformers is too old for it
uv venv ../venvs/gemma --python 3.12
uv pip install --python ../venvs/gemma/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ../venvs/gemma/bin/python transformers==5.27.1 accelerate
../venvs/gemma/bin/hf download google/gemma-4-12B-it   # ~23 GB into the Hugging Face cache (skip if already there);
#   gemma_server.py looks in ~/.cache/huggingface - with HF_HOME set elsewhere, start it with --model <path>

# 6. (optional) local Ollama, the last resort: install Ollama (https://ollama.com), then
ollama pull qwen3.5:4b

# 7. check everything
python check_env.py           # packages, GPU, model, input files (read-only)
```

The model (~2.5 GB) downloads automatically from Hugging Face on the first transcribe run (into `~/.cache/huggingface`).

## Every session

```bash
cd ~/projects/Parakeet_Tamil_Kili
source parakeet-tamil-kili/.venv/bin/activate     # keys and tokens come from .env automatically

# in a second terminal, when running the fix stage with local Gemma:
../venvs/gemma/bin/python gemma_server.py         # leave it running; Ctrl+C when done

# in a second terminal, when reviewing (from the project folder):
source ../env.sh                                  # if you use env.sh: keeps Label Studio's data in labelstudio-data/
LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh      # then open http://localhost:8080
```

## Flow

```
Hugging Face source dataset                      one file per run; data/download_state.json = the last one
        │
        │  0. download     modules/download.py
        ▼
data/input_parquet/*.parquet                     source parquet files (downloaded, or copied in by you)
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
        │  5. review in Label Studio  →  6. Export JSON
        ▼
data/labelstudio_export/<export>.json
        │
        │  7. dataset      modules/build_dataset.py
        ▼
data/metadata/<parquet>.json                     + reviewed_transcript, review_status, reviewer, reviewed_at
data/dataset/<prefix>-NNNNNN-of-TTTTTT.parquet   final dataset (see "Final dataset")
data/dataset/<parquet>/manifest.jsonl            NeMo training manifest (local paths - do not publish)
data/dataset/summary.json
        │
        │  8. hf upload    (only the parquet files)
        ▼
your Hugging Face dataset repo
```

Everything under `data/` is git-ignored.

## Run

```bash
python pipeline.py next            # download the next source file + stages 1-4 on it
python pipeline.py --limit 16      # quick test on 16 clips
python pipeline.py                 # stages 1-4 on every parquet in data/input_parquet
python pipeline.py transcribe      # or one stage: download | extract | transcribe | fix | labelstudio | dataset
python pipeline.py fix --backend gemma --thinking off --batch-size 6    # fix stage options: see "LLM clean-up"
```

Re-running is safe: WAVs that exist are kept, finished records are skipped, and transcripts / reviews are never
lost. Ctrl+C saves progress; run the same command to continue. `--overwrite` redoes the work.
`--batch-size N` overrides the config for one run: for `transcribe` it is clips per GPU batch
(`transcribe.batch_size`; a CUDA out-of-memory error halves it automatically), for `fix` clips per LLM request
(`codeswitch.batch_size`).

The source columns used (id, audio, metadata) are set in `config.yaml` (`extract`, `dataset.columns`) - change them
for a dataset with other column names.

## LLM clean-up (stage 3, `fix`)

The LLM rewrites every English-origin word written in Tamil script in English (ஸோ → so, பஸ்ல → bus-ல), fixes clear
Tamil spelling mistakes (spoken Tamil is kept) and adds punctuation. It must not translate, add, drop or reorder
words. Answers that fail the checks (word count, length, English words kept, script) fall back to the raw text
(`fix_status: fallback`, the rejected text in `fix_candidate`), so review starts from the raw text there.

- Behaviour: edit `prompts/codeswitch.txt` (no code change). Models, order and settings: `config.yaml → codeswitch`.
- Every clip records the model that answered it in `fix_model` (for example `gemini/gemini-3.8-flash`).
- Cloud models see the text you send (the Gemini free tier may use it). Use `gemma` or `ollama` to keep data local.

### The models

| `--backend` | Model(s) | Runs on | Key in `.env` | Limits |
|---|---|---|---|---|
| `gemini` | `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-3.6-flash` | Google AI Studio | `GEMINI_API_KEY` | free tier: **20 requests per day per model**, 5 per minute, 250K tokens per minute. Resets at midnight Pacific time (08:00 UTC). Your usage: AI Studio → Rate Limit |
| `orcarouter` | `deepseek/deepseek-v4.1-flash-1214-free` (DeepSeek V4.1 Flash) | OrcaRouter cloud | `ORCAROUTER_API_KEY` | free, rate-limited (HTTP 429 at the limit) |
| `groq` | `qwen/qwen3.8-27b` | Groq cloud | `GROQ_API_KEY` | free tier: per-minute and per-day token limits, small requests only |
| `gemma` | `gemma-4-12B-it` | **this GPU**, via `gemma_server.py` | - | no limits; ~23 GB GPU memory; thinking can be switched on ([below](#local-gemma-gemma_serverpy)) |
| `ollama` | `qwen3.5:4b` | this machine, via Ollama | - | no limits; needs Ollama installed and running |

A provider whose key is missing from `.env` is left out of the chain (with a message). Get the keys from
https://aistudio.google.com (Get API key), https://orcarouter.ai (console → API keys) and
https://console.groq.com (API Keys).

### Running the fix stage

```bash
python pipeline.py fix                           # whole chain: Gemini → DeepSeek → Groq → Gemma → Ollama
python pipeline.py fix --backend gemini          # only the Gemini models (they still fall back to each other)
python pipeline.py fix --backend orcarouter      # only DeepSeek V4.1 Flash (OrcaRouter)
python pipeline.py fix --backend groq            # only Groq
python pipeline.py fix --backend gemma           # only local Gemma - start gemma_server.py first (see below)
python pipeline.py fix --backend ollama          # only local Ollama - `ollama serve` must be running
python pipeline.py fix --limit 30                # try it on the first 30 clips first
```

Options for the fix stage (they can be combined):

| Option | Effect |
|---|---|
| `--backend NAME` | use one provider instead of the whole chain: `gemini` / `orcarouter` / `groq` / `gemma` / `ollama` |
| `--batch-size N` | clips per LLM request for this run (overrides `codeswitch.batch_size`) - see [Batch size](#batch-size) |
| `--thinking off\|budget\|full` | Gemma's thinking for this run (overrides `codeswitch.gemma.thinking`) - see [Thinking](#thinking-gemma) |
| `--limit N` | only the first N clips of each parquet (for testing) |
| `--parquet FILE` | only this source file (default: every parquet in `data/input_parquet/`) |
| `--overwrite` | run the LLM again on clips that already have a result (`ok` / `fallback`); without it only new and `error` clips are sent |
| `--eval` | score instead of fix - see [Comparing models](#comparing-models---eval) |

The run is resumable: progress is saved after every batch, Ctrl+C is safe, and running the same command again
continues with the clips that are left (clips with `fix_status: error` are tried again). Clips already reviewed in
Label Studio are never sent.

**Long runs in the background**, with a log you can follow:

```bash
nohup python pipeline.py fix --backend gemma > data/fix.log 2>&1 &
tail -f data/fix.log                             # progress bar: clips done / left, time per clip; Ctrl+C stops only tail
```

At the end the log prints `fix status: {'ok': …, 'fallback': …, 'error': …, 'changed': …}`.

### Batch size

One request carries several **consecutive clips of one conversation** (the LLM sees the context, and fewer
requests are needed). The default is `codeswitch.batch_size: 6` in `config.yaml`; `--batch-size N` overrides it for
one run. It is one value for the whole chain, not per model.

| Model | Recommended | Why |
|---|---|---|
| Gemini | 6-15 | the free tier counts **requests**, not clips: 20 requests a day is 120 clips per model at 6, 300 at 15. Tokens are no problem |
| DeepSeek (OrcaRouter) | 6-15 | large context window; rate-limited per request |
| Groq | 6 | larger requests hit the free tier's request-size limit (they are then split in half automatically, which costs time) |
| Gemma, thinking `off` | 6-15 | ~2 s per clip either way |
| Gemma, thinking `budget` | 6 | the thinking budget is shared by the whole batch: more clips means less thought per clip |
| Gemma, thinking `full` | **1** | thought grows with the batch; at 6 it never reached the answer |
| Ollama (4B model) | 3-6 | a small model loses track in long requests |

```bash
python pipeline.py fix --backend gemini --batch-size 15     # more clips per Gemini request
python pipeline.py fix --backend gemma --batch-size 10      # one run only; config.yaml is unchanged
```

If a request is still too large for a model, the batch is split in half automatically.

### Local Gemma (`gemma_server.py`)

Gemma 4 12B runs on this GPU through a small server, `gemma_server.py`, in its **own venv** (`../venvs/gemma`):
the kili venv's transformers is too old for Gemma 4, and upgrading it there could break NeMo. The fix stage talks to
the server like to a cloud API (`http://127.0.0.1:8790`; port 8765 is the live transcriber).

**Start it** in a second terminal and leave it running while `fix` runs:

```bash
cd <project>
../venvs/gemma/bin/python gemma_server.py                # model loads on the first request (~1.5 min)
../venvs/gemma/bin/python gemma_server.py --preload      # or load it right away
curl -s http://127.0.0.1:8790/health                     # {"ok": true, "model": ..., "loaded": true/false}
```

Then, in the first terminal: `python pipeline.py fix --backend gemma` (or the whole chain - Gemma is used when the
cloud models fail). Ctrl+C stops the server. If the server is not running, the chain notices at once and moves on.

| Server option | Default | Meaning |
|---|---|---|
| `--model PATH` | `~/.cache/huggingface/hub/models--google--gemma-4-12B-it` | model folder, or a Hugging Face cache folder |
| `--port N` | 8790 | change `codeswitch.gemma.url` in `config.yaml` to match |
| `--idle-min N` | 15 | frees the GPU after N minutes without requests (reloads on the next one) |
| `--preload` | off | load the model at start-up instead of on the first request |
| `--thinking off\|budget\|full` | `off` | thinking for requests that do not say (the fix stage always says - see below) |
| `--thinking-budget N` | 1000 | default thought tokens in `budget` mode |
| `--full-thinking-max N` | 8000 | thought token limit in `full` mode (16,000 ran out of memory on a 32 GB GPU) |
| `--max-tokens N` | 2048 | limit for the answer itself (after the thought) |

**GPU memory:** the model takes ~22.3 GB (bf16). Only while it is loaded: the server frees it after `--idle-min`
idle minutes. Don't run the transcribe stage at the same time as a loaded Gemma - finish transcribing first.
Out of GPU memory → the server answers HTTP 503 and the chain moves on to the next model.

**Speed** (RTX 5090, thinking off): ~11 s per batch of 6 clips, ~2 s per clip - about an hour for 2,000 clips.

### Thinking (Gemma)

Gemma can think before it answers. Three modes:

| Mode | What it does | Measured (RTX 5090) | Use with |
|---|---|---|---|
| `off` (default) | answers straight away | 6 clips in 12 s | any batch size |
| `budget` | thinks for at most `thinking_budget` tokens (1000); if not done, the thought is closed for it and it must answer | 6 clips in 45 s | `--batch-size 6` |
| `full` | thinks until it is done, up to 8,000 tokens | over 10 min for 1 clip | `--batch-size 1` only; too slow for bulk work |

**Switch it for one run:**

```bash
python pipeline.py fix --backend gemma                                  # off (config default)
python pipeline.py fix --backend gemma --thinking budget                # think up to 1000 tokens per batch
python pipeline.py fix --backend gemma --thinking full --batch-size 1   # think fully, one clip at a time
```

**Change the default** in `config.yaml`:

```yaml
codeswitch:
  gemma:
    thinking: "off"          # "off" | "budget" | "full"  (keep the quotes)
    thinking_budget: 1000    # thought tokens in "budget" mode - more = slower, more careful
```

- The thought is returned separately and never ends up in the transcript.
- With thinking on, `fix_model` records the mode (`gemma/gemma-4-12B-it+budget`), and `--eval` keeps separate
  results per mode.
- Thinking is not automatically better: in a test it "corrected" சர்வை (meant as *sir-ஐ*) to *survey*. Compare
  the modes with `--eval` before a long run.

**Other models:** their thinking is set with `extra_body` in `config.yaml`: Groq and Ollama use
`reasoning_effort: none` (off), DeepSeek `reasoning_effort: low` (OrcaRouter accepts only `low` / `medium` /
`high`). The Gemini models use their default.

### Comparing models (`--eval`)

`--eval` runs a model on the clips you **already reviewed** (needs `python pipeline.py dataset` first) and compares
raw vs LLM text against your reviewed text. The metadata is not changed.

```bash
python pipeline.py fix --eval                                     # the first model of the chain
python pipeline.py fix --eval --backend orcarouter                # DeepSeek
python pipeline.py fix --eval --backend gemma                     # local Gemma, thinking off
python pipeline.py fix --eval --backend gemma --thinking budget   # local Gemma, thinking budget
```

It prints word and character error rates (raw → LLM) and how many clips got closer to your text, and writes
`data/eval/codeswitch_<parquet>_<model>.csv` (raw / LLM / reviewed side by side). Results are cached per model:
running it again only sends the clips not scored yet.

### LLM fallback chain

Free LLM APIs run out of daily quota and are often overloaded (HTTP 503) or slow (timeouts). The fix stage therefore
uses a **chain of models in order of preference** and moves down it when a model fails. It **stays on the model that
works** and only re-checks a preferred model now and then, with one quick request, so a busy model does not slow down
every batch.

The chain is `config.yaml → codeswitch.chain`, default `[gemini, orcarouter, groq, gemma, ollama]`. A provider can
list several models (`gemini: models: [...]`); each model has its own daily quota, so each one is a separate step:

```
gemini-3.8-flash → gemini-4-hydrogen → gemini-3.6-flash → DeepSeek V4.1 Flash (OrcaRouter)
   preferred
  → Groq qwen3.8-27b → Gemma 4 12B (local, gemma_server.py) → Ollama qwen3.5:4b (local)
                                                                    last resort
```

**Change the order or leave a model out** by editing the list, for example `chain: [gemma]` (local only) or
`chain: [orcarouter, gemma]`. For one run, `--backend NAME` does the same with a single provider.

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
| HTTP 402, out of credit (paid APIs) | none | model skipped for the rest of the run |
| "Request too large" (Groq free tier) / HTTP 413 | none | batch split in half for the same model (again if needed); a single clip still too large goes to the next model |
| No valid JSON in the answer | none | the next model answers this batch (no cooldown) |
| Bad key, unknown model (other 4xx) | none | **the run stops** - fix `config.yaml` / `.env` |
| Every model out of daily quota, or 3 batches in a row failed on all models | - | **the run stops**; finished clips are saved, run the same command later |

A **timeout** (`The read operation timed out`) is not a used-up quota: the model accepted the request but was too
slow or overloaded. It is retried after the cooldown. A used-up Gemini quota answers at once with HTTP 429.

**Settings** (`config.yaml → codeswitch`; a value under a provider, or under one model in `models:`, overrides the
general one)

| Setting | Default | Meaning |
|---|---|---|
| `chain` | `[gemini, orcarouter, groq, gemma, ollama]` | providers, in order of preference |
| `batch_size` | 6 | clips per request ([Batch size](#batch-size)); `--batch-size` for one run |
| `<provider>.models` | - | that provider's models, in order of preference |
| `<provider>.model` | per provider | the model id (OrcaRouter `deepseek/deepseek-v4.1-flash-1214-free`, Groq `qwen/qwen3.8-27b`, …) |
| `retries` | 5 (Gemini models / OrcaRouter: 3, Gemma / Ollama: 1) | retries on a per-minute 429; also on 5xx / timeouts for the last model in line |
| `busy_retries` | 1 | retries on 5xx / timeouts while another model is left to fall back on |
| `cooldown_sec` | 900 (15 min) | how long a failed model is skipped before it is re-checked |
| `timeout_sec` | 180 (Gemini models: 60, OrcaRouter: 120, Gemma / Ollama: 600) | time limit for one request |
| `min_interval_sec` | per provider (Gemini 6.5, OrcaRouter 3, Groq 2.5) | minimum gap between two requests to the same model (free-tier rate limits) |
| `extra_body` | per provider | extra request fields, e.g. `{reasoning_effort: none}` |
| `gemma.thinking` | `"off"` | Gemma thinking: `"off"` / `"budget"` / `"full"`; `--thinking` for one run |
| `gemma.thinking_budget` | 1000 | thought tokens in `budget` mode |
| `gemma.url`, `ollama.url` | `http://127.0.0.1:8790/…`, `http://localhost:11434/…` | where the local servers listen |

**Reading the log**

| Log line | Meaning |
|---|---|
| `LLM chain: a -> b -> c` | the chain for this run, printed at the start |
| `codeswitch: skipping <provider>: no API key` | that provider has no key in `.env` and is left out |
| `<model>: HTTP 503, waiting 5 s (...)` | a retry on the same model |
| `<model>: The read operation timed out, retrying in 5 s` | the model was too slow; one more try |
| `<model>: unavailable (...) - not tried again for 15 min` | the model failed this batch and is on cooldown |
| `now using <model>` | a later model answered; following batches start with it |
| `<model>: still unavailable (...) - not tried again for 15 min` | the quick re-check of a preferred model failed |
| `back to <model>` | the quick re-check succeeded; the run uses the preferred model again |
| `<model>: daily quota used up - skipped for the rest of this run` | the model is out of quota until the next run |
| `<model>: request too large - splitting the batch in half` | the batch was too big for this model |
| `... (is gemma_server.py running? ...)` | the Gemma server is not started |

Cooldowns and used-up quotas are kept **only for the current run**. A new run starts again at the first model in
the chain; if that model is still out of quota, the first batch finds out again and moves on. When you know the
Gemini quota is used up for the day, start with `--backend orcarouter` or `--backend gemma` instead.

## Label Studio review

1. Start it from the project folder: `LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh`, open http://localhost:8080 (from Windows too).
   `LS_BIN` tells the script where Label Studio is installed (it only looks in `~/venvs/labelstudio` by itself).
   If you use `env.sh`, run `source ../env.sh` first, so Label Studio keeps its database, account and projects in
   `labelstudio-data/` (otherwise they go to `~/.local/share/label-studio`).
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
one series over all sources with 6 digits and named with `config.yaml → dataset.name_prefix` (`tanglish_train`):

```
zhagaram_train-00000-of-00097  ->  tanglish_train-000000-of-000194.parquet, tanglish_train-000001-of-000194.parquet
zhagaram_train-00001-of-00097  ->  tanglish_train-000002-of-000194.parquet, tanglish_train-000003-of-000194.parquet
```

Remove `name_prefix` to keep the source file's own prefix.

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
set -a; source .env; set +a                                      # HF_TOKEN with WRITE access to the repo
hf upload <user>/<repo> data/dataset . --repo-type dataset --include "tanglish_train-*.parquet"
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
| `config.yaml` | paths, download source, model, LLM, dataset columns, Label Studio document root |
| `requirements.txt` | Python packages and environment setup |
| `LICENSE`, `NOTICE` | Apache-2.0 licence text; copyright and third-party notices |
| `.env.example` | template for `.env` (LLM API keys, Label Studio token, Hugging Face token; `.env` itself is git-ignored) |
| `check_env.py` | read-only environment check (`--load-model` also test-loads the model on the GPU) |
| `modules/config.py` | loads config.yaml, resolves paths |
| `modules/jsonio.py` | UTF-8, atomic JSON read / write |
| `modules/download.py` | stage 0 – download the next source file |
| `modules/extract_parquet.py` | stage 1 – extract |
| `modules/transcribe.py` | stage 2 – transcribe |
| `modules/codeswitch.py` | stage 3 – LLM clean-up, model fallback chain and `--eval` |
| `gemma_server.py` | local Gemma 4 12B server for the fix stage (runs in `../venvs/gemma`; thinking off / budget / full) |
| `prompts/codeswitch.txt` | the LLM instructions and examples |
| `modules/labelstudio.py` | stage 4 – Label Studio import file |
| `modules/build_dataset.py` | stage 7 – final dataset |
| `labelstudio/label_config.xml` | Label Studio labeling interface |
| `labelstudio/start_labelstudio.sh` | starts Label Studio with local file serving |
| `labelstudio/ls_upload.py` | stage 5 – one command: import file → Label Studio project (labeling setup, audio storage, tasks, prelabel); token in `.env` as `LABEL_STUDIO_TOKEN` |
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
| OrcaRouter / DeepSeek, Groq APIs (optional) | their terms of service; your own API keys |
| [Gemma 4](https://ai.google.dev/gemma/docs/gemma_4_license) model weights (optional) | Apache-2.0 |
| Ollama and its models (optional) | their own licences and terms of use |

**Datasets you build with this pipeline** are not covered by this licence: their licence depends on the source
audio you put in. Check that your source data allows what you plan to do (for example publishing on Hugging Face).

## Credits

ASR model and inference code: [shrirajh/parakeet-tamil-kili](https://github.com/shrirajh/parakeet-tamil-kili).
This repository contains only the pipeline around it.

## A–Z process steps (commands only)

```bash
# A. get the project
git clone <this repo url> ~/projects/Parakeet_Tamil_Kili
cd ~/projects/Parakeet_Tamil_Kili

# B. kili venv (torch, NeMo, kili)
git clone https://github.com/shrirajh/parakeet-tamil-kili.git
(cd parakeet-tamil-kili && uv sync)
source parakeet-tamil-kili/.venv/bin/activate
uv pip install -r requirements.txt

# C. Label Studio venv
uv venv ../venvs/labelstudio --python 3.12           # Python 3.12 via uv (not the system python3)
uv pip install --python ../venvs/labelstudio/bin/python "label-studio==1.23.2" "sentry-sdk==2.77.0"

# D. LLM keys + HF_TOKEN (Hugging Face)
cp .env.example .env
nano .env

# E. (optional) local Gemma venv + model
uv venv ../venvs/gemma --python 3.12
uv pip install --python ../venvs/gemma/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ../venvs/gemma/bin/python transformers==5.27.1 accelerate
../venvs/gemma/bin/hf download google/gemma-4-12B-it

# F. (optional) local Ollama
ollama pull qwen3.5:4b

# G. check the setup
python check_env.py

# H. every session
cd ~/projects/Parakeet_Tamil_Kili
source parakeet-tamil-kili/.venv/bin/activate

# I. stage 0: get the next source file (one per run; data/download_state.json = last one)
python pipeline.py next                            # download + stages 1-4 in one go -> then continue at R
python pipeline.py --parquet data/input_parquet/<file>.parquet    # continue that file if "next" was interrupted
python pipeline.py download                        # or: only download, then K, L, N, Q one by one

# J. (optional) quick test
python pipeline.py --limit 16

# K. stage 1: extract audio
python pipeline.py extract --parquet data/input_parquet/<file>.parquet

# L. stage 2: transcribe
python pipeline.py transcribe --parquet data/input_parquet/<file>.parquet

# M. (only for --backend gemma) start Gemma in a second terminal
../venvs/gemma/bin/python gemma_server.py

# N. stage 3: LLM clean-up
python pipeline.py fix --parquet data/input_parquet/<file>.parquet
python pipeline.py fix --parquet data/input_parquet/<file>.parquet --backend gemma --thinking off --batch-size 6

# O. (optional) in the background, with a log
nohup python pipeline.py fix --parquet data/input_parquet/<file>.parquet --backend gemma > data/fix.log 2>&1 &
tail -f data/fix.log

# P. (optional) apply the Claude review + write "manual_correction needed.txt"
python data/claude_review/apply_review.py

# Q. stage 4: build the Label Studio import file
python pipeline.py labelstudio --parquet data/input_parquet/<file>.parquet

# R. stage 5: start Label Studio on the HPC in tmux (keeps running after VS Code closes), port 8090
tmux new -s ls                                     # already exists? -> tmux attach -t ls
cd ~/projects/Parakeet_Tamil_Kili
source ../env.sh                                   # must show: Database ... labelstudio-data
PORT=8090 LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh
# Ctrl+B then D = leave it running | tmux attach -t ls = back | Ctrl+C then exit = stop
# laptop: VS Code Ports tab -> forward 8090 -> open http://127.0.0.1:8090 (sign up / log in)

# S. (once) API token: Label Studio -> avatar -> Account & Settings -> Personal Access Token -> Create
nano .env                                          # add these 2 lines (token lasts 200 years, refreshed per run):
# LABEL_STUDIO_TOKEN=<paste token>
# LABEL_STUDIO_URL=http://localhost:8090

# T. one command: create project "tanglish-dataset_<file>" + labeling setup (label_config.xml)
#    + audio Local files storage (no Sync) + import tasks + "Use predictions to prelabel tasks" on
python3 labelstudio/ls_upload.py <part>            # e.g. 00003; no argument = every import file
                                                   # a project that already has tasks is skipped (no duplicates)

# U. open the project link it prints (http://localhost:8090/projects/<id>/ -> use 127.0.0.1:8090 on the laptop)
#    Data Manager: filter "listen" not empty to do the "manual_correction needed.txt" clips first

# V. review: Space play, edit text, 1 correct / 2 corrected / 3 reject, Ctrl+Enter submit
#    only submitted tasks go into the dataset; rejected ones are left out

# W. stage 6: project -> Export -> JSON (downloads to the laptop) -> put it on the HPC:
mkdir -p data/labelstudio_export                   # on the HPC, once
#    copy via ssh: run on the LAPTOP in Windows PowerShell (not the VS Code terminal, that one is on the HPC)
#    hpc-ssh = Host in the laptop's ~/.ssh/config (Cloudflare tunnel); -C compresses, fast even for big exports
# scp -C "C:\Users\<you>\Downloads\<export>.json" hpc-ssh:/home/sdvn_ssh/venujan/tanglish-train-data/Parakeet_Tamil_Kili/data/labelstudio_export/
#    any file: scp -C "C:\path\to\file" hpc-ssh:/destination/folder/
#    (VS Code drag-and-drop onto the folder also works, but is slow for files of a few MB or more)
ls -lt data/labelstudio_export/                    # newest file on top = the one the dataset stage uses
# each export has all reviews so far: export again any time, the newest wins

# X. stage 7: build the dataset: reviews -> metadata JSON (reviewed_transcript, review_status) -> data/dataset/
python pipeline.py dataset --parquet data/input_parquet/<file>.parquet                       # newest export
python pipeline.py dataset --parquet data/input_parquet/<file>.parquet --export data/labelstudio_export/<export>.json
# prints "N reviews applied, M tasks not reviewed yet"; review more -> export again -> re-run X (safe)
# several parts = one project each: give each part its own --export

# Y. check the output
ls -lh data/dataset/
python -c "import pyarrow.parquet as pq; print(pq.read_schema('data/dataset/<part>.parquet').metadata[b'created_by'].decode())"

# Z. stage 8: upload to Hugging Face
set -a; source .env; set +a                        # HF_TOKEN with write access
hf upload <user>/<repo> data/dataset . --repo-type dataset --include "tanglish_train-*.parquet"
```
