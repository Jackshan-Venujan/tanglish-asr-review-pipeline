# One cycle: one source file from download to Hugging Face

Commands in order, for the `manual-correction-holdback` branch. The examples use source file **00006**.
For another file, change the number everywhere. Full details are in [readme.md](readme.md).

| Step | What happens | Who |
|---|---|---|
| 1 | Open the project and activate the venv | you |
| 2 | Download, extract, transcribe, write the Claude batches | pipeline (GPU) |
| 3 | Correct the transcripts | Claude Code session |
| 4 | Read the answers, split, build the parquet files | pipeline |
| 5 | Check the result | you |
| 6 | Upload to Hugging Face | pipeline |

## 1. Set up the terminal

```bash
cd ~/venujan/tanglish-train-data/Parakeet_Tamil_Kili
source parakeet-tamil-kili/.venv/bin/activate
git branch --show-current        # must print: manual-correction-holdback
```

## 2. Download, extract and transcribe

Use **one** of these:

```bash
python pipeline.py next              # the next file in order
python pipeline.py next --00006      # or a file you choose (same as: next --index 6)
```

The run stops by itself after writing the batch files `data/claude_review/<file>/in_000.json`, `in_001.json` and so on
(100 clips each, about 20 files).

**If it is interrupted:** when the download had already finished, do not run plain `next` again, because it takes the
following file. Continue the same file with:

```bash
python pipeline.py --parquet data/input_parquet/zhagaram_train-00006-of-00097.parquet --no-upload
```

## 3. Claude correction

Paste this into a **Claude Code session** opened in the project folder (it is not a terminal command):

```text
Do the Claude review of data/claude_review/zhagaram_train-00006-of-00097: follow prompts/claude_review.txt and
write out_NNN.json for every in_NNN.json that has no answer yet (or whose answer was NOT APPLIED).
```

After each batch Claude runs the command below, which checks the answer and saves it into
`data/metadata/<file>.json` (`fixed_transcript`, `fix_model`, `claude_status`, `manual_check`). It never splits, builds
or uploads. You can run it yourself at any time to see how many clips are `still to do`:

```bash
python pipeline.py claude --parquet data/input_parquet/zhagaram_train-00006-of-00097.parquet
```

Check that every `in_` file has an `out_` file. The two numbers must be the same:

```bash
ls data/claude_review/zhagaram_train-00006-of-00097/in_*.json | wc -l
ls data/claude_review/zhagaram_train-00006-of-00097/out_*.json | wc -l
```

## 4. Split and build the dataset

```bash
python pipeline.py --parquet data/input_parquet/zhagaram_train-00006-of-00097.parquet --no-upload
```

- `auto_ok` clips go into 2 parquet files in `data/dataset/`.
- `needs_manual` clips are copied to `data/manual_correction/<file>/` and wait until the very end.
- `data/manual_correction_needed_<NNNNN>.txt` (for example `data/manual_correction_needed_00007.txt`) lists the same clips: text and what to listen for.
- **`NOT APPLIED` or `still to do: N` (N above 0):** some batches are missing or were refused. Repeat step 3, then run
  this command again.

Without `--no-upload`, this command also uploads to Hugging Face at the end, before you can check the files.

## 5. Check the result

```bash
ls -lh data/dataset/*.parquet
cat data/dataset/summary.json
```

In `summary.json`, `kept` is the number of clips in the dataset and `held_back` is the number waiting for manual
correction. 00006 was published as one file, so from 00007 on the part numbers
are the source number x 2 minus 1, and the source number x 2 (`single_part_files` in config.yaml):

| Source file | Parquet files |
|---|---|
| 00006 | `tanglish_train-000012-of-000194.parquet` (one file) |
| 00007 | `tanglish_train-000013-of-000194.parquet`, `tanglish_train-000014-of-000194.parquet` |
| 00010 | `tanglish_train-000019-of-000194.parquet`, `tanglish_train-000020-of-000194.parquet` |

## 6. Upload to Hugging Face

```bash
# check only, sends nothing: every repo should show "repo found", with no WARNING or FAILED
python pipeline.py upload --dry-run --parquet data/input_parquet/zhagaram_train-00006-of-00097.parquet

# real upload, to every repo in config.yaml (upload.repos)
python pipeline.py upload --parquet data/input_parquet/zhagaram_train-00006-of-00097.parquet
```

**`not uploaded to: <repo>`:** the other repos still got the files. `HF_TOKEN` in `.env` needs write access to the failed
repo; for an organisation repo such as `LankaAI/...`, add that under **Org permissions** of the token. Then send to that
repo only:

```bash
python pipeline.py upload --parquet data/input_parquet/zhagaram_train-00006-of-00097.parquet --repo LankaAI/tamil-english-podcast-speech-transcription
```

The cycle is finished. Start the next file from step 2.

## Files 00003, 00004 and 00005

These are already built from their Label Studio reviews, so there is no need to run them again.

## After the last source file: manual correction (once)

**First** refresh the 00005 folder. Its clips were already reviewed in Label Studio; this leaves only the 40 rejected
ones in it, so the other 515 are not reviewed and published twice:

```bash
python pipeline.py split --parquet data/input_parquet/zhagaram_train-00005-of-00097.parquet
```

Then, with Label Studio running (see readme.md):

```bash
python pipeline.py manual                      # all held-back clips -> one Label Studio project
# review every clip, Export -> JSON, copy the export to data/labelstudio_export/
python pipeline.py dataset --manual            # newest export -> tanglish_train_manual-*.parquet
python pipeline.py upload --manual --dry-run   # check only
python pipeline.py upload --manual
```
