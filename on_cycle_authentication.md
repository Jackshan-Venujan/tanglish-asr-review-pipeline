# GitHub authentication

## Using the right account in a new repo

A new repo you clone over SSH will use the RMCV-Rajapaksha key unless you run this inside it:

```bash
git config core.sshCommand "ssh -i ~/.ssh/id_ed25519_venujan -o IdentitiesOnly=yes"
```

## If you don't want to type the passphrase

The GitHub CLI (`gh`) is already logged in here as Jackshan-Venujan. Run this once to push through that login instead:

```bash
git remote set-url origin https://github.com/Jackshan-Venujan/tanglish-asr-review-pipeline.git
```
