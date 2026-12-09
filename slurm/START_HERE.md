# Running these jobs — complete instructions

No programming needed. You will copy and paste three lines, answer one prompt, and wait.

## Before you start (5 minutes, in a web browser)

1. Make a free account at **https://huggingface.co** if you do not have one.
2. Open **https://huggingface.co/google/cellgemma-e4b** → click **"Agree and access repository"**.
3. Open **https://huggingface.co/datasets/vevotx/Tahoe-100M** → click **"Agree and access repository"**.
4. Open **https://huggingface.co/settings/tokens** → **"Create new token"** → choose type **Read** → **Create** →
   **copy the token** (it starts with `hf_`). Keep it on your clipboard for step 2 below.

These let the computer download the AI model we are testing. Steps 2 and 3 are one-time clicks.

## Step 1 — Connect to your cluster

Log in to your HPC cluster the way you normally do (SSH to the login node). You should see a text prompt.

## Step 2 — Paste these three lines

```
git clone -b gpu-run-dec07 https://github.com/Obed-Ababio/calibrated-virtual-cell.git
cd calibrated-virtual-cell
bash slurm/go.sh
```

That is the whole job. `go.sh` figures out your cluster's settings by itself, installs what it needs,
rehearses the pipeline, and submits every job.

**It will pause once** and ask you to paste the Hugging Face token from the preparation step. Paste it and
press Enter. (The screen stays blank while you paste — that is normal, it hides the token.) If it asks
"Add token as git credential?", answer **n**.

*If Obed sent you a token instead*, skip the browser preparation entirely and run this before `go.sh`:
`export HF_TOKEN=the_token_he_sent` — there will then be no prompt at all.

The first run takes about 10 minutes before it finishes submitting. After that it prints **DONE**.

## Step 3 — Wait

The jobs run on their own, including overnight. To see whether they are still going:

```
squeue -u $USER
```

An empty list means everything has finished. Expect **12 to 30 hours** in total depending on how busy the
cluster is and how many GPUs you get at once.

You do not need to stay logged in. Nothing is lost if your connection drops.

## Step 4 — Tell Obed

When `squeue` is empty, send Obed one message saying the jobs are done. The results upload themselves
automatically; he can take it from there. If he asks for the log files, they are in the `logs` folder
inside `calibrated-virtual-cell`.

## If something goes wrong

Re-running `bash slurm/go.sh` is always safe. It picks up where it left off and never repeats finished work.

If you see a red **STOPPED** message, read it — it says exactly what to fix (usually the Hugging Face
access clicks in the preparation step). If you cannot tell what it means, copy the last 20 lines of what
you see and send them to Obed.

## What this is computing

A test of whether AI "virtual cell" models can predict how human cells respond to drugs. Each job runs a
large language model over thousands of cell samples and compares its predictions against real laboratory
measurements. Roughly 60 GPU-hours of computation.
