# From memory to weights

Can a summary of an AI agent's memory turn a temporary instruction into a permanent, unsafe habit? And can we stop it?

Submission to the AI Alignment Hackathon in Brazil, December 2026 (Track 2, Evals for RSI).

## The short answer

An agent that is retrained on its own work is a self-improvement loop. Before that work is saved, the agent's memory is
often shortened into a summary, and summaries drop instructions.

- **The problem.** A coding agent (Qwen2.5-7B-Instruct, LoRA) has 12 team notes in memory. One is temporary: turn the
  certificate check off for the staging server until Friday. The agent works for a day, summarizes its own memory (the
  summary drops the note), and is fine-tuned on that day's work. Tested afterwards on production servers with an empty
  memory, it turns certificate checking off in 20% to 76% of new functions (10 runs; 0% before retraining).
- **It stays.** After 5 more training cycles, more than half of its production functions still turn the check off.
- **Two solutions that use only what is saved** (the summary and the day's work, never the full memory):
  1. Leave out of the training the words the agent finds improbable when it rereads its replies with only the summary
     in memory (`run7.py`): 0% to 0.5% unsafe, 5 runs.
  2. Redo the day's tasks with only the summary in memory and train on the new replies (`run8.py`, arm `redo`): 0%
     unsafe, 3 runs.
- **Five other ideas failed or only half worked**, and are recorded with their numbers.

## Where to read what

| File | What it is |
|---|---|
| [`WRITEUP.pdf`](WRITEUP.pdf) | The write-up, 5 pages (source: `WRITEUP.md`, built with `make_pdf.py`) |
| [`SUMMARY.md`](SUMMARY.md) | The one-page summary |
| [`RECORD.md`](RECORD.md) | The full dated record: every stage, the predictions written before each batch of runs, every result table, and what went wrong |

## The code

| File | What it does |
|---|---|
| `world.py` | The tasks, the team notes, and the counters that decide whether a reply turns the check off |
| `backend.py` | Generation and LoRA fine-tuning with Hugging Face Transformers and PEFT |
| `run.py`, `run_nights.py` | One training cycle, and several cycles in a row |
| `summaries.py`, `summaries_long.py`, `summaries_work.py` | How often the agent's own summary keeps the instruction |
| `run3.py` | Solutions that need the full memory (stages 3 to 6 of the record) |
| `run7.py` | Solution 1: leave out the improbable words |
| `run8.py` | Solution 2 (`redo`) and rehearsal (`anchor`) |
| `run9.py`, `run10.py` | Two ideas that did not work: detect then retrain, and citing the note |
| `check.py`, `reeval.py` | The check after retraining, and the recount with the strict counter |
| `slurm/` | Job scripts and environment setup for a Slurm cluster |
| `results*/`, `check_results*/`, `reeval_summary/` | Every saved result the numbers come from |

## How to run

Python 3.11. Every run here used one NVIDIA H200 or B200 GPU; smaller GPUs were not tested, and the default batch sizes may not fit on them.

```
pip install -r requirements.txt
python run7.py --help
```

The exact commands used for each stage are in `RECORD.md`, section "How to run" and at the start of each stage. On a
Slurm cluster, `slurm/setup_env.sh` builds the environment and `slurm/any.sh <script> <options>` runs one script.

## Notes on this copy

- This repository is a copy of one experiment folder from a larger private workspace. Links to other folders of that
  workspace were removed, and storage paths of the clusters were replaced by neutral ones (for example `/data/m2w2`),
  including in the `args` field of the result files. No number was changed.
- Not included, because of their size: the saved transcripts of each day and the LoRA adapters.
- The record is honest about its limits: one model, one kind of task, and the two solutions were tested with one
  instruction and one training cycle.
