# Tanglish ASR review pipeline

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Turns a parquet speech dataset into a **checked Tamil / Tanglish transcript dataset**:

```
download → WAV + JSON → Parakeet Tamil Kili transcript (GPU) → Claude correction → split → final parquet → Hugging Face
                                                                                     └→ clips that need a person: kept aside, corrected at the very end
```

- **ASR:** [shrirajh/parakeet-tamil-kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) (NeMo, Parakeet TDT 0.6B fine-tuned for Tamil)
- **Correction:** Claude, in a Claude Code session: writes English words that the ASR put in Tamil script in English,
  fixes misheard words that the sentence makes certain, Tamil spelling and punctuation, and marks every clip
  `auto_ok` (sure) or `needs_manual` (a person must listen)
- **Publishing:** the `auto_ok` clips go straight into the parquet files and to Hugging Face, with no Label Studio step
- **Manual correction:** the `needs_manual` clips (audio + text) wait in `data/manual_correction/` and are reviewed by
  a person in Label Studio once, after the last source file
- **Output:** parquet files ready for Hugging Face, plus a NeMo training manifest

Also included: a **live microphone transcriber** using the same model.

> **Changed in this version:** the LLM clean-up (`fix`: Gemini → OrcaRouter → Groq → Gemma → Ollama) took too long
> and is **disconnected** from the pipeline. Claude now does that work on the raw Parakeet text. The LLM code is still
> there (`config.yaml → pipeline.llm_fix: true` switches it back on). Label Studio is now only used for the manual
> correction at the end.

## Why this project

Good speech datasets for **Tamil–English code-switched speech (Tanglish)** are rare, and transcribing audio by hand
from scratch is slow. This project makes it faster: a Tamil ASR model writes a first draft, Claude fixes the typical
problems (English words written in Tamil script, misheard words, spelling, punctuation), and a person only listens to
the clips Claude is not sure about. The result is a Tanglish speech dataset for training and evaluating
speech-recognition models.

Why each part is there:

| Part | Problem it solves |
|---|---|
| Parakeet Tamil Kili (ASR) | typing every clip from scratch is the slowest part of building a dataset |
| Claude correction | the ASR writes English words in Tamil script (ஸோ instead of *so*), mishears words and leaves out punctuation; Claude fixes what the context makes certain and says which clips it is not sure about |
| Split (hold back) | about 3 in 4 clips are right after Claude; publishing those at once, and correcting the rest later in one go, saves most of the review time |
| Label Studio (at the end) | the clips Claude is not sure about must be heard by a person |
| Final parquet build | a fixed, documented format (columns, file names, sizes) that can be uploaded to Hugging Face as it is |

## How it works – the pipeline

One source parquet file goes through these stages. From stage 1 on, every stage reads and adds to the same metadata JSON
(`data/metadata/<parquet>.json`), so any stage can be re-run, and an interrupted stage just continues.

| Stage | Step | Command | Done by | Input → output |
|---|---|---|---|---|
| 0 | **Download** | `python pipeline.py download` | CPU | next source parquet from Hugging Face → `data/input_parquet/` |
| 1 | **Extract** | `python pipeline.py extract` | CPU | source parquet → one WAV per row (16 kHz mono) + metadata JSON |
| 2 | **Transcribe** | `python pipeline.py transcribe` | GPU (Parakeet) | WAV → raw transcript |
| 3 | **Claude correction** | `python pipeline.py claude` writes the batches; **Claude** corrects them in a Claude Code session | Claude | raw transcript → corrected text; every clip `auto_ok` or `needs_manual` |
| 4 | **Split (hold back)** | `python pipeline.py split` | CPU | `auto_ok` clips continue; `needs_manual` clips (WAV + text) are copied to `data/manual_correction/` and wait until the end |
| 5 | **Build dataset** | `python pipeline.py dataset` | CPU | `auto_ok` clips with Claude's text → 2 parquet files per source + NeMo manifest |
| 6 | **Upload** | `python pipeline.py upload` | network | parquet files → Hugging Face dataset repos |
| M | **At the very end: manual correction** | `python pipeline.py manual`, review, `dataset --manual`, `upload --manual` | **a person** | every held-back clip of every source file → one Label Studio project → `tanglish_train_manual-*.parquet` → Hugging Face |

**Two commands per source file:** `python pipeline.py next` does stages 0–3 and stops for Claude. After Claude has
written its answers, `python pipeline.py --parquet data/input_parquet/<file>.parquet` does 3–6 (details in the next
section). The same stage numbers are used everywhere in this file and in the log lines (`[3 claude]`, `[4 split]` …).

### Two commands: from download to Hugging Face

```bash
# from the project folder with the venv active
python pipeline.py next
#   -> downloads the next file, extracts, transcribes, writes the Claude batch files, then STOPS:
#      "20 batch files for Claude: data/claude_review/<file>/in_000.json ... in_019.json"

# then, in a Claude Code session, say what the run printed, for example:
#   "Do the Claude review of data/claude_review/zhagaram_train-00006-of-00097: follow prompts/claude_review.txt
#    and write out_NNN.json for every in_NNN.json that has no answer yet."

# then the SAME file continues (do not use "next" again, it would download the following file)
python pipeline.py --parquet data/input_parquet/<file>.parquet
#   -> reads Claude's answers, split (needs_manual clips to data/manual_correction/), task file
#      (data/labelstudio_import/, same format as before), parquet files, Hugging Face
```

What the commands do, in order:

| # | Step | Same as running |
|---|---|---|
| 0 | downloads the **next** source file from Hugging Face | `python pipeline.py download` |
| 1 | extracts the audio (WAV) and creates the metadata JSON | `python pipeline.py extract` |
| 2 | transcribes every clip with Parakeet (GPU) | `python pipeline.py transcribe` |
| 3 | reads Claude's answers that exist; writes batch files for the clips still to do | `python pipeline.py claude` |
| | *stops here until Claude has answered every batch* | |
| 4 | splits: `auto_ok` continue, `needs_manual` are copied to `data/manual_correction/<file>/` | `python pipeline.py split` |
| 4 | writes the task file `data/labelstudio_import/tanglish-dataset_<file>.json`, the same format as with the LLM (`llm_transcript` = Claude's text) | `python pipeline.py labelstudio` |
| 5 | builds the 2 parquet files of this source from the `auto_ok` clips | `python pipeline.py dataset` |
| 6 | uploads them to every repo in `config.yaml → upload.repos` | `python pipeline.py upload --parquet …` |

- **Interrupted** (Ctrl+C, error)? Run the `--parquet` command again. Finished work is skipped.
- **A batch answer was refused** (`NOT APPLIED … out_007.json: missing [...]`): Claude left out an id, added one,
  wrote an empty text or a status other than `auto_ok` / `needs_manual`. Nothing of that file was used. Ask Claude to
  write that file again, then run the `--parquet` command again.
- **Hugging Face upload failed** (token, network): the run still ends normally. The parquet files are ready in
  `data/dataset/`, and the last lines print the `upload` command to send them later.
- **Do not want the upload this time:** add `--no-upload` (or set `config.yaml → pipeline.upload: false`).
- **Test runs** with `--limit N` never build or upload parquet files.

### Which command to run

| Command | Stages | Use it to |
|---|---|---|
| `python pipeline.py next` | 0–3 | **the next source file**: download, extract, transcribe, write the Claude batches |
| `python pipeline.py --parquet data/input_parquet/<file>.parquet` | 1–6 | **after Claude**: read its answers, split, build the parquet files, upload. Also continues an interrupted file |
| `python pipeline.py --parquet … --no-upload` | 1–5 | the same, without the Hugging Face upload |
| `python pipeline.py next --00007` | 0–3 | the same for **the file you choose** (here 00007) instead of the next one; `--index 7` also works |
| `python pipeline.py download` | 0 | only download the next file (or a chosen one: `download --00007`) |
| `python pipeline.py <stage> --parquet …` | one | run one stage: `extract`, `transcribe`, `claude`, `split`, `labelstudio` (task file), `dataset` or `upload` |
| `python pipeline.py` | 1–6 | run on **every** parquet in `data/input_parquet/` |
| `python pipeline.py upload --parquet data/input_parquet/<file>.parquet` | 6 | upload the 2 parquet files of that source again (token from `.env`) |
| `python pipeline.py manual` | M | **at the very end:** every held-back clip → one Label Studio project |
| `python pipeline.py dataset --manual` | M | after that review: `tanglish_train_manual-*.parquet` |
| `python pipeline.py upload --manual` | M | upload only the manual-correction files |
| `python pipeline.py fix --parquet …` | – | the old LLM clean-up, **not in the chain any more** (see [LLM clean-up](#llm-clean-up-disconnected-fix)) |

### Routine for each source file

1. `python pipeline.py next`. It downloads one file, runs stages 1–3 and stops with the batch files for Claude.
2. In a Claude Code session, give Claude the sentence the run printed. Claude writes `out_000.json`, `out_001.json` …
   next to the `in_NNN.json` files.
3. `python pipeline.py --parquet data/input_parquet/<file>.parquet`: Claude's answers are read in, the
   `needs_manual` clips go to `data/manual_correction/<file>/`, the 2 parquet files are built and uploaded.
   If it says `still to do: N`, some batch is missing or was refused: back to 2 for those files.
4. Next source file: back to 1. The held-back clips pile up in `data/manual_correction/`; they are done once, after
   the last source file (see [Manual correction at the end](#manual-correction-at-the-end-held-back-clips)).

## Step by step: one source file from start to finish

Each stage below processes one source file. Replace `<file>` with its name without `.parquet`, for example
`zhagaram_train-00006-of-00097`. If you leave out `--parquet`, the stage runs on every parquet in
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
python pipeline.py next                            # or: download, then stages 1-3 on that file
```

- **What it does:** downloads **one** file per run from
  [zhagaramlabs/tamil-conversational-speech](https://huggingface.co/datasets/zhagaramlabs/tamil-conversational-speech)
  (`data/tanglish/`, about 700 MB each).
- **Output:** `data/input_parquet/zhagaram_train-NNNNN-of-00097.parquet`.
- **Access (once):** the dataset is gated. Accept its terms on its Hugging Face page, then put a token of that same
  account in `.env` as `HF_TOKEN=hf_...` (a fine-grained token needs read access to gated repos).
- **Which file is next:** `data/download_state.json` remembers the last finished file and each run takes the next
  number. The first run takes `start_index` (`00004`); the last file is `00096`, because the series starts at `00000`.
  A failed download is tried again on the next run. To move the whole series, edit
  `last_index` (the next run takes `last_index` + 1).
- **Choosing a file:** add its number to `download` or `next`: `--00007` (or `--index 7`). A file that is already in
  `data/input_parquet/` is not downloaded again. The normal order does not change: a later run without a number still
  takes the file after `last_index`.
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

### Stage 3 – Claude correction

```bash
python pipeline.py claude --parquet data/input_parquet/<file>.parquet   # part of both commands; alone if you like
```

There is no Anthropic API key in `.env`, so Claude does not run inside the pipeline. The pipeline and a Claude Code
session hand files to each other:

| File | Written by | Content |
|---|---|---|
| `data/claude_review/<file>/in_NNN.json` | the pipeline | 100 consecutive clips: `id`, `conv` (conversation), `raw` (Parakeet text), plus `context_before` / `context_after` (the clips around the batch) |
| `data/claude_review/<file>/out_NNN.json` | Claude | for every clip: `text` (corrected), `status` (`auto_ok` / `needs_manual`), `changes`, `suggestions`, `listen` |

- **What Claude does** (rules in `prompts/claude_review.txt`): English words in Tamil script → English
  (ஸோ → so), English word + Tamil suffix → `phone-ல`, misheard words that the sentence makes certain
  (கெடிச்சி → கழிச்சி, seat capital → seed capital), clear Tamil spelling mistakes, punctuation `. , ?` only. It
  never translates, rephrases, fixes grammar, or adds or drops words. A correction it is not 95 % sure of is not
  made: it becomes a `suggestion`, and the clip is `needs_manual`.
- **Film titles** are written in the script of their own language: a Tamil title in Tamil script (Kadal → கடல்), an
  English title in English letters (மாஸ்டர் → Master, ஜெயிலர் → Jailer). A heard title that is not a real
  film is corrected only when exactly one real film sounds the same **and** fits the clues in the conversation
  (director, actors, year). No such film, two candidates, or clues that don't fit: the clip goes to manual correction
  with the likely title as a suggestion. The LLM prompt (`prompts/codeswitch.txt`) has the same rule.
- **How to ask Claude:** the run prints the sentence to use, for example
  "Do the Claude review of data/claude_review/zhagaram_train-00006-of-00097: follow prompts/claude_review.txt and
  write out_NNN.json for every in_NNN.json that has no answer yet."
- **Reading the answers:** the next run (`--parquet …`, or `claude`) checks each `out_NNN.json`: every id exactly
  once, a text for each, a valid status. A file that fails is refused as a whole (`NOT APPLIED`) and must be written
  again. Correcting an answer file later is fine: the changed clips are read in again.
- **Extra safety:** a clip is made `needs_manual` even when Claude said `auto_ok` if it has a suggestion or a listen
  note, or if its word count moved a lot from the raw text (words added or dropped). Nobody hears an `auto_ok` clip
  before it is published.
- **Saved batch by batch:** Claude runs the `claude` stage after every `out_NNN.json`, so the corrections appear in
  `data/metadata/<file>.json` 100 clips at a time. This stage never splits, builds or uploads.
- **What it writes per clip:** `fixed_transcript` (Claude's text), `fix_model` (`claude/<model>`), `claude_status`
  (`auto_ok` / `needs_manual`) and `manual_check` (what to listen for, with Claude's suggestions; `null` for
  `auto_ok`). Nothing else; what Claude changed and why stays in `out_NNN.json`.
- **Settings:** `config.yaml → claude_review` (`batch_size`, `context_clips`, `model`).
- **Check:** `reviewed: auto_ok N, needs_manual M | still to do: 0`. While clips are still to do, the run stops here
  and nothing is split or published.

### Stage 4 – Split: hold back the clips that need a person

```bash
python pipeline.py split --parquet data/input_parquet/<file>.parquet   # part of the second command; alone if you like
```

- **What it does:** copies the clips with `claude_status: needs_manual` aside; the `auto_ok` clips continue. A clip a
  person already marked correct / corrected in Label Studio (part 00005) is not held back.
- **needs_manual clips** are copied to `data/manual_correction/<file>/`: `audio/<id>.wav` (a copy) and `clips.json`
  (the text and `manual_check`). They are left out of this file's dataset.
- **Safe to re-run:** reviews already in `clips.json` are kept.
- **Readable list:** `data/manual_correction_needed_<NNNNN>.txt` has the same clips with their text and what to listen for. It is rewritten by every `split`.
- **Check:** the log line `auto_ok N (into the dataset) | needs_manual M -> data/manual_correction/<file>`.
  Example, part 00005: 1,445 auto_ok, 555 needs_manual (205 MB).

**Task file** (`[4 task file]`, part of the second command; alone: `python pipeline.py labelstudio --parquet …`):
`data/labelstudio_import/tanglish-dataset_<file>.json`, the **same format as with the LLM** - only the text now
comes from Claude:

| Field | Content |
|---|---|
| `llm_transcript` | Claude's corrected text (the text that is published) |
| `auto_transcript` | the raw Parakeet text |
| `llm` | `ok` |
| `listen` | empty (clips with something to listen for are held back, not in this file) |
| `predictions[0].result[0].value.text` | Claude's text again (the Label Studio pre-fill) |
| `record_id`, `audio`, `info`, `file_name`, `duration`, … | as before |

It holds the `auto_ok` clips only, and is **not uploaded to Label Studio**: it is there to read or search. The
parquet files are built from the metadata JSON, with the same text. (To review it in Label Studio anyway:
`python3 labelstudio/ls_upload.py <file>`, then `dataset --export …`.)

### Stage 5 – Build the dataset

```bash
python pipeline.py dataset --parquet data/input_parquet/<file>.parquet   # part of the second command
```

- **What it does:** builds the final dataset of this source from its `auto_ok` clips, with Claude's text as
  `tanglish_transcript`. Held-back clips are not in it.
- **The 2 parquet files of a source are smaller** than a full source (only its `auto_ok` clips); the names stay the
  same (`tanglish_train-000012-of-000194.parquet` …).
- **Output:** 2 parquet files in `data/dataset/` (see [Final dataset](#final-dataset) for the names), a NeMo
  manifest in `data/dataset/<file>/manifest.jsonl` and a summary in `data/dataset/summary.json`.
- **Check:** `review status: {…, 'held_back': …, 'auto_ok': …}` and the 2 file names with rows and MB.
- **Older files** (00003, 00004, reviewed in Label Studio before this change): `dataset` by name still reads their
  Label Studio export, as before (`--export data/labelstudio_export/<export>.json`, or the newest one).

### Stage 6 – Upload to Hugging Face

```bash
python pipeline.py upload --dry-run --parquet data/input_parquet/<file>.parquet   # check only, sends nothing
python pipeline.py upload --parquet data/input_parquet/<file>.parquet             # upload to every repo in the list
python pipeline.py upload --parquet data/input_parquet/<file>.parquet --repo <user>/<repo>   # to this repo only
```

The second command (`--parquet …` after Claude) ends with this upload by itself; the lines above are for sending
again or by hand.

How it knows what to upload and where:

| Question | Where the answer comes from |
|---|---|
| Which repos? | `upload.repos` in `config.yaml` (every repo in the list), or `--repo` for one run |
| Where inside the repo? | `upload.path_in_repo` in `config.yaml`; `""` = top level, or a folder name |
| Which files? | `--parquet` picks the source file; its 2 final parts are taken from `data/dataset/`. Without `--parquet`: every parquet file in `data/dataset/` |
| Which account? | `HF_TOKEN` in `.env`, read automatically (no `hf auth login` needed) |

```yaml
# config.yaml
upload:
  repos:                                    # put # in front of a repo to skip it
    - LankaAI/tamil-english-podcast-speech-transcription
    - Venujan007/tanglish-speech-podcast-asr-dataset
  path_in_repo: ""
```

- **Several repos:** one command sends the same files to each repo, one after the other, in the order of the list.
  If one fails, the others still get their upload, and the last line says `not uploaded to: <repo>`. Fix the
  problem, then send to just that one with `--repo`.
- **Before the first upload:** run the `--dry-run` line. Every repo should show `repo found`, with no `WARNING` or
  `FAILED`.
- **Token:** it needs **write** access to each repo; read access is enough for the download only. For a repo of an
  organisation, your account also needs write permission there. Change it at https://huggingface.co/settings/tokens.
- **`Repository Not Found`:** the repo does not exist (it is not created for you), the name is wrong, or the token has
  no access to it.
- **Files with the same name are replaced** in the repo.
- **Commit message:** each parquet file is its own commit, `Upload <file name>`, for example
  `Upload tanglish_train-000008-of-000194.parquet`. The number comes from the file name.
- **Never upload** `manifest.jsonl`: it contains local paths. This command leaves it out.
- **Check:** the files are listed on the repo's **Files** tab.

## Manual correction at the end (held-back clips)

Do this once, after the last source file has been through stages 0–6. Until then the clips just wait in
`data/manual_correction/` (one folder per source file, each with its own WAV copies and `clips.json`).

```bash
# 1. start Label Studio (see "Label Studio" below), then one project with every held-back clip
python pipeline.py manual                      # project "tanglish-dataset_manual_correction"
python pipeline.py manual --no-ls-upload       # or only the import file, upload later with ls_upload.py

# 2. review in Label Studio: listen, correct, correct / corrected / reject (here reject = left out for good)
#    the LISTEN: note above the audio says why the clip was held back and which words to check

# 3. export (Export -> JSON, copy to data/labelstudio_export/ as below), then build the files
python pipeline.py dataset --manual            # newest export, or add --export data/labelstudio_export/<file>.json

# 4. upload them
python pipeline.py upload --manual --dry-run   # check only
python pipeline.py upload --manual
```

- **Output:** `data/dataset/tanglish_train_manual-000001-of-00000N.parquet` (as many parts as needed to stay under
  `max_parquet_mb`), with the same columns as the other files, and `data/dataset/manual_correction/manifest.jsonl`.
- **The review results** are written into each `data/manual_correction/<file>/clips.json`. You can export part-way,
  run step 3, and run it again later: the files are rebuilt from all reviews so far.
- **One project, built once:** the upload skips a project that already has tasks. Run `manual` after **all** source
  files are split, or new held-back clips will not get into the project.
- **Settings:** `config.yaml → holdback.manual_dir`.

### Label Studio: start, upload, export

**Start Label Studio** in a second terminal (or tmux) from the project folder, and leave it running:

```bash
source ../env.sh                                   # if you use env.sh: keeps the projects in labelstudio-data/
PORT=8090 LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh
```

**Upload by hand** (only if `manual` did not do it: `--no-ls-upload`, or Label Studio was not running):

```bash
python3 labelstudio/ls_upload.py data/labelstudio_import/tanglish-dataset_manual_correction.json
```

- **What it does:** creates the project, sets up the labeling screen and the audio folders, imports the tasks, turns
  on the pre-filled text, and prints the project link.
- **Needs (once):** `LABEL_STUDIO_TOKEN` and `LABEL_STUDIO_URL=http://localhost:8090` in `.env`. Create the token in
  Label Studio: avatar → Account & Settings → Personal Access Token.
- **`Cannot reach Label Studio`:** it is not running, or `LABEL_STUDIO_URL` has the wrong port.
- **`project already has N tasks - skipped`:** nothing was uploaded. The script never changes a project that has
  tasks. To replace them, see "Re-importing a rebuilt tasks file" in [Label Studio review](#label-studio-review).

**Export:** in the project, **Export → JSON**. If the browser runs on your laptop and the project on a server (HPC),
copy the file over **from the laptop** (Windows PowerShell, not the VS Code terminal):

```powershell
scp -C "C:\Users\<you>\Downloads\<export>.json" <ssh-host>:<project folder>/data/labelstudio_export/

scp -C "$HOME\Downloads\<export>.json" hpc-ssh:/home/sdvn_ssh/venujan/tanglish-train-data/Parakeet_Tamil_Kili/data/labelstudio_export/
```

- **`<ssh-host>`:** the `Host` name in the laptop's `~/.ssh/config`, the same one VS Code uses.
- **Output:** `data/labelstudio_export/project-<n>-at-<date>.json`.
- **Check:** `ls -lt data/labelstudio_export/` shows the new file on top.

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
#    HF_TOKEN=hf_...  Hugging Face token: download (accept the source dataset's terms first, see stage 0)
#                     and upload (needs WRITE access to your dataset repos, see stage 6)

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

# in a second terminal, only for the manual correction at the end (from the project folder):
source ../env.sh                                  # if you use env.sh: keeps Label Studio's data in labelstudio-data/
PORT=8090 LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh   # then open http://localhost:8090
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
        │  3. claude       modules/claude_review.py + prompts/claude_review.txt
        │                  data/claude_review/<parquet>/in_NNN.json  ──▶ Claude Code session ──▶ out_NNN.json
        ▼
data/metadata/<parquet>.json                     + fixed_transcript, fix_model, claude_status, manual_check
        │  4. split        modules/holdback.py
        ├──────────────────────────────────────▶ data/manual_correction/<parquet>/audio/*.wav + clips.json
        │  auto_ok                                       (needs_manual: waits for the end, stage M)
        │  5. dataset      modules/build_dataset.py
        ▼
data/dataset/<prefix>-NNNNNN-of-TTTTTT.parquet   final dataset (see "Final dataset")
data/dataset/<parquet>/manifest.jsonl            NeMo training manifest (local paths - do not publish)
data/dataset/summary.json
        │
        │  6. upload       modules/upload.py (only the parquet files)
        ▼
your Hugging Face dataset repos

At the very end (M): data/manual_correction/*/clips.json → python pipeline.py manual → one Label Studio project
→ review → export → dataset --manual → data/dataset/<prefix>_manual-NNNNNN-of-NNNNNN.parquet → upload --manual

        also after 4:  labelstudio  modules/labelstudio.py → data/labelstudio_import/tanglish-dataset_<parquet>.json
                       (same task format as with the LLM, llm_transcript = Claude's text; to read, not uploaded)

Disconnected (run by name only): fix (LLM clean-up, modules/codeswitch.py).
```

Everything under `data/` is git-ignored.

## Run

```bash
python pipeline.py next            # download the next source file + stages 1-3, then stop for Claude
python pipeline.py --parquet data/input_parquet/<file>.parquet   # after Claude: stages 3-6 (split, parquet, upload)
python pipeline.py --limit 16      # quick test on 16 clips (never builds or uploads parquet files)
python pipeline.py                 # stages 1-6 on every parquet in data/input_parquet
python pipeline.py transcribe      # or one stage: download | extract | transcribe | claude | split | dataset | upload
python pipeline.py manual          # at the very end: the held-back clips -> one Label Studio project
```

Re-running is safe: WAVs that exist are kept, finished records are skipped, and transcripts / reviews are never
lost. Ctrl+C saves progress; run the same command to continue. `--overwrite` redoes the work.
`--batch-size N` overrides the config for one run: for `transcribe` it is clips per GPU batch
(`transcribe.batch_size`; a CUDA out-of-memory error halves it automatically). The Claude batch size is
`config.yaml → claude_review.batch_size`.

The source columns used (id, audio, metadata) are set in `config.yaml` (`extract`, `dataset.columns`) - change them
for a dataset with other column names.

## LLM clean-up (disconnected, `fix`)

> **Not part of the pipeline any more:** it took too long, and Claude now does this work (stage 3). Everything below
> still works when you run `python pipeline.py fix` by name. To put it back in front of Claude, set
> `config.yaml → pipeline.llm_fix: true`, or add `--gemini` / `--orcarouter` / `--groq` / `--gemma` / `--ollama` to
> `next` or `--parquet …` for one run. Claude then also sees the LLM's text (`"text"` in the batch files).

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
python pipeline.py fix --backend gemma           # only local Gemma (its server starts and stops by itself)
python pipeline.py fix --backend ollama          # only local Ollama - `ollama serve` must be running
python pipeline.py fix --limit 30                # try it on the first 30 clips first
```

Options for the fix stage (they can be combined):

| Option | Effect |
|---|---|
| `--backend NAME` | use one provider instead of the whole chain: `gemini` / `orcarouter` / `groq` / `gemma` / `ollama` |
| `--gemini` `--orcarouter` `--groq` `--gemma` `--ollama` | short for `--backend NAME`; also work with `next` and with `python pipeline.py` |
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

### Run it overnight with tmux (laptop off)

The work runs on the HPC; tmux keeps it running after the laptop
disconnects, sleeps or shuts down. Only the HPC must stay on.

```bash
# 1. open a tmux session called "fix"  (already exists? -> tmux attach -t fix)
tmux new -s fix

# 2. inside tmux: go to the project and turn on the Python environment
cd /home/sdvn_ssh/venujan/tanglish-train-data/Parakeet_Tamil_Kili
source parakeet-tamil-kili/.venv/bin/activate

# 3. start the whole LLM chain; if every model is out of quota, wait 30 minutes and continue by itself
until python pipeline.py fix --parquet data/input_parquet/<file>.parquet; do echo "waiting 30 min"; sleep 1800; done

# 4. wait until the clip count in the progress bar goes up (the first count can take a few minutes)

# 5. leave it running: press Ctrl+B, let go, then press D  ->  [detached (from session fix)]

# 6. check from the normal terminal that it is still running
pgrep -af "pipeline.py fix"
```

**Transcription overnight** (download → extract → transcribe → Claude batch files) works the same way; it stops by
itself when the batch files are written:

```bash
tmux new -s run                                    # then steps 2 above (cd + activate)
python pipeline.py next                            # prints the batch files for Claude at the end
# Ctrl+B, then D = leave it running | pgrep -af "pipeline.py" = check | tmux attach -t run = back
```

**When can the laptop be turned off?** When step 6 prints a line with `pipeline.py fix`. If it prints nothing, the fix is
not running: go back with `tmux attach -t fix` and read the message (often Enter was not pressed after pasting).

**Why Ctrl+B, then D?** It leaves ("detaches" from) the session while the work inside continues. Ctrl+B tells tmux that
the next key is a command; D means detach. Don't leave with Ctrl+C: that stops the fix.

**In the morning:** connect to the HPC and go back into the session:

```bash
tmux attach -t fix
```

| You see | Meaning | What to do |
|---|---|---|
| `done in N min` | finished | `python pipeline.py --parquet data/input_parquet/<file>.parquet` (continues with the Claude batch files, stage 3) |
| the progress bar still moving | still working | leave it running: Ctrl+B, then D |
| `waiting 30 min` | no model could answer | nothing, it tries again by itself |
| `timed out`, `unavailable`, `HTTP 503` | a model is overloaded | nothing, the chain retries or moves to the next model |
| the same other error again and again | for example a wrong API key | Ctrl+C, fix the problem, start again |

Other tmux commands:

| To | Command |
|---|---|
| List the tmux sessions | `tmux ls` |
| Stop the work | Ctrl+C inside the session (finished clips are saved; the same command continues) |
| Close the session when finished | `exit` inside the session |

What the command in step 3 does:

| Part | Meaning |
|---|---|
| `until ...; do ...; done` | repeat until `fix` finishes without an error |
| `python pipeline.py fix --parquet ...` | the real work; every run continues with the clips that are left |
| `echo "waiting 30 min"` | shows on the screen that it is waiting |
| `sleep 1800` | pause this loop for 1,800 seconds before the next try (it does not put the HPC to sleep) |

What happens during the night:

1. The cloud models work first: Gemini → OrcaRouter → Groq.
2. When none of them can answer, `fix` starts the local Gemma server and continues with it.
3. When all clips are done, `fix` stops the Gemma server, the GPU is free and the loop ends.

Good to know:

- **No `--backend`:** with it, only that one model is used and the chain cannot switch to the next one.
- **Gemma needs no session of its own:** `fix` starts its server when the cloud models run out and stops it at the end.
  The 30-minute wait is then only a safety net, for example when the GPU is full.
- **Only one `fix` per file at a time:** two runs on the same file overwrite each other's results. Check first with
  `pgrep -af "pipeline.py fix"`; it prints nothing when no run is active.
- **The time left in the progress bar is only a guess:** it changes when the chain moves to a faster or slower model.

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

**It starts and stops by itself** (`codeswitch.gemma.server.auto_start: true` in `config.yaml`):

- **Start:** when the chain reaches Gemma for the first time, or at once with `--backend gemma`. The log says
  `server started`; the first answer takes 1-2 minutes because the model is loading.
- **Stop:** when `fix` ends - all clips done, out of quota, an error or Ctrl+C. The log says
  `server stopped, GPU memory is free`. It also stops if `fix` is killed or its terminal is closed.
- **In between:** if a cloud model comes back, the chain returns to it. Gemma frees the GPU after 15 idle minutes and
  loads again when needed.
- **Server log:** `data/gemma_server.log`. If Gemma does not start, the reason is there.

**Start it yourself** (optional, for example to try it or to use the options below). `fix` then uses your server and
does not stop it:

```bash
cd <project>
../venvs/gemma/bin/python gemma_server.py                # model loads on the first request (~1.5 min)
../venvs/gemma/bin/python gemma_server.py --preload      # or load it right away
curl -s http://127.0.0.1:8790/health                     # {"ok": true, "model": ..., "loaded": true/false}
```

Ctrl+C stops a server you started yourself.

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
| `the Gemma server stopped while starting` or `... (see data/gemma_server.log)` | the local Gemma server has a problem; the reason is at the end of `data/gemma_server.log` |

Cooldowns and used-up quotas are kept **only for the current run**. A new run starts again at the first model in
the chain; if that model is still out of quota, the first batch finds out again and moves on. When you know the
Gemini quota is used up for the day, start with `--backend orcarouter` or `--backend gemma` instead.

## Label Studio review

Label Studio is only used for the [manual correction at the end](#manual-correction-at-the-end-held-back-clips)
(and was used for the older files 00003 and 00004). `python pipeline.py manual` does steps 2–5 for you; follow them
only to set up a project by hand.

1. Start it from the project folder: `PORT=8090 LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh`, open http://localhost:8090 (from Windows too).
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
| `listen` | `LISTEN: …` = what to check by ear, for clips in `data/manual_correction needed.txt`; otherwise empty |
| `file_name`, `duration`, `category`, `start_time`, `end_time`, `tamil_prob` | from the source parquet (fields the source has no data for are left out) |
| `record_id`, `audio`, `info` | clip id (links the review back to the metadata), audio URL, the clip details line |

**Re-importing a rebuilt tasks file** into the same project adds every clip again. Export and run
`python pipeline.py dataset` first (reviewed clips are then left out of the rebuilt file), then
in the task list tick the header checkbox (selects all tasks) → **Tasks → Delete tasks**, then import. Don't use
Delete Project: it also removes the labeling interface, storage and prelabel settings.

## Final dataset

`python pipeline.py dataset --parquet data/input_parquet/<file>.parquet` (part of the second command)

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
| 4 | `tanglish_transcript` | **the final transcript**: Claude's text (`auto_ok` clips), or the Label Studio review (manual-correction files, older files) |
| 5–6 | `start_sec`, `end_sec` | from the source |
| 7 | `duration` | clip length in seconds |
| 8–10 | `tanglish_score`, `acoustic_ta_prob`, `acoustic_en_prob` | from the source |
| 11–12 | `segment_id`, `conversation_id` | from the source |

The raw ASR text, Claude's notes and the routes stay in `data/metadata/*.json` only. Each parquet file also
carries hidden file metadata `created_by` (`config.yaml → dataset.created_by`):

```bash
python -c "import pyarrow.parquet as pq; print(pq.read_schema('data/dataset/<file>.parquet').metadata[b'created_by'].decode())"
```

**Upload to Hugging Face** - only the parquet files, never `manifest.jsonl` (it contains local paths).
Repos: `config.yaml` → `upload.repos`; token: `HF_TOKEN` in `.env` with write access:

```bash
python pipeline.py upload --dry-run                # check the token and the repos, sends nothing
python pipeline.py upload --parquet data/input_parquet/<file>.parquet   # the 2 parts of this source file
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
| `modules/upload.py` | stage 6 – upload the final parquet files to Hugging Face |
| `modules/claude_review.py` | stage 3 – writes the Claude batch files, checks and reads Claude's answers into the metadata |
| `modules/holdback.py` | stage 4 – route every clip `auto_ok` / `needs_manual`, copy the needs_manual ones to `data/manual_correction/` |
| `modules/extract_parquet.py` | stage 1 – extract |
| `modules/transcribe.py` | stage 2 – transcribe |
| `modules/local_server.py` | `fix` (disconnected) – starts and stops the local Gemma server |
| `modules/codeswitch.py` | `fix` (disconnected) – LLM clean-up, model fallback chain and `--eval` |
| `gemma_server.py` | local Gemma 4 12B server for the fix stage (runs in `../venvs/gemma`; thinking off / budget / full) |
| `prompts/codeswitch.txt` | the LLM instructions and examples (`fix`, disconnected) |
| `prompts/claude_review.txt` | stage 3 – Claude's instructions: English words, suffixes, misheard words, spelling, punctuation; mark each clip `auto_ok` / `needs_manual`; input / output format of the batch files |
| `modules/labelstudio.py` | stage M – Label Studio import file |
| `modules/build_dataset.py` | stage 5 – final dataset (and the manual-correction files) |
| `labelstudio/label_config.xml` | Label Studio labeling interface |
| `labelstudio/start_labelstudio.sh` | starts Label Studio with local file serving |
| `labelstudio/ls_upload.py` | stage M – one command: import file → Label Studio project (labeling setup, audio storage, tasks, prelabel); token in `.env` as `LABEL_STUDIO_TOKEN` |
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

# I. the next source file: download + stage 1 extract + stage 2 transcribe + stage 3 Claude batch files, then stop
python pipeline.py next
python pipeline.py download                        # or: only download, then K, L, N one by one

# J. (optional) quick test (never builds or uploads parquet files)
python pipeline.py --limit 16

# K. stage 1: extract audio
python pipeline.py extract --parquet data/input_parquet/<file>.parquet

# L. stage 2: transcribe
python pipeline.py transcribe --parquet data/input_parquet/<file>.parquet

# M. (optional) overnight in tmux, laptop off (Ctrl+B then D = leave it running | tmux attach -t run = back)
tmux new -s run                                    # then, inside it, from the project folder with the venv active:
python pipeline.py next

# N. stage 3: Claude batch files -> data/claude_review/<file>/in_NNN.json ("next" already did this)
python pipeline.py claude --parquet data/input_parquet/<file>.parquet

# O. stage 3: in a Claude Code session, say (the run prints this sentence):
#    "Do the Claude review of data/claude_review/<file>: follow prompts/claude_review.txt and write out_NNN.json
#     for every in_NNN.json that has no answer yet."

# P. after Claude: read the answers + stage 4 split + stage 5 parquet files + stage 6 Hugging Face upload
python pipeline.py --parquet data/input_parquet/<file>.parquet
python pipeline.py --parquet data/input_parquet/<file>.parquet --no-upload     # or without the upload
#    "still to do: N" / "NOT APPLIED out_NNN.json" -> ask Claude to (re)write those files, then P again

# Q. check the output
ls -lh data/dataset/ data/manual_correction/
python -c "import pyarrow.parquet as pq; print(pq.read_schema('data/dataset/<part>.parquet').metadata[b'created_by'].decode())"

# R. stage 6 again / by hand: upload to Hugging Face
python pipeline.py upload --dry-run --parquet data/input_parquet/<file>.parquet   # check the token and the repos
python pipeline.py upload --parquet data/input_parquet/<file>.parquet             # the 2 parts of this source file

# S. next source file: back to I

# T. Label Studio (only for ZZ): start it on the HPC in tmux (keeps running after VS Code closes), port 8090
tmux new -s ls                                     # already exists? -> tmux attach -t ls
cd ~/projects/Parakeet_Tamil_Kili
source ../env.sh                                   # must show: Database ... labelstudio-data
PORT=8090 LS_BIN=../venvs/labelstudio/bin/label-studio bash labelstudio/start_labelstudio.sh
# Ctrl+B then D = leave it running | tmux attach -t ls = back | Ctrl+C then exit = stop
# laptop: VS Code Ports tab -> forward 8090 -> open http://127.0.0.1:8090 (sign up / log in)

# U. (once) API token: Label Studio -> avatar -> Account & Settings -> Personal Access Token -> Create
nano .env                                          # add these 2 lines (token lasts 200 years, refreshed per run):
# LABEL_STUDIO_TOKEN=<paste token>
# LABEL_STUDIO_URL=http://localhost:8090

# V. export from Label Studio: project -> Export -> JSON (downloads to the laptop) -> put it on the HPC:
mkdir -p data/labelstudio_export                   # on the HPC, once
#    copy via ssh: run on the LAPTOP in Windows PowerShell (not the VS Code terminal, that one is on the HPC)
#    hpc-ssh = Host in the laptop's ~/.ssh/config (Cloudflare tunnel); -C compresses, fast even for big exports
# scp -C "C:\Users\<you>\Downloads\<export>.json" hpc-ssh:/home/sdvn_ssh/venujan/tanglish-train-data/Parakeet_Tamil_Kili/data/labelstudio_export/
ls -lt data/labelstudio_export/                    # newest file on top = the one the dataset stage uses

# ZZ. after the LAST source file: the held-back clips (data/manual_correction/), Label Studio running (T, U)
python pipeline.py manual                          # one Label Studio project with all of them
#    review: Space play, 1 correct / 2 corrected / 3 reject, Ctrl+Enter -> Export JSON -> data/labelstudio_export/ (V)
python pipeline.py dataset --manual                # -> data/dataset/tanglish_train_manual-*.parquet
python pipeline.py upload --manual
```
