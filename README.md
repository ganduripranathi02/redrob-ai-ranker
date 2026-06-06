# Redrob Ranker

CPU-only candidate ranking system for the Data and AI Challenge.

Run:

```bash
python redrob_ranker/rank.py --candidates challenge_raw/'[PUB] India_runs_data_and_ai_challenge'/India_runs_data_and_ai_challenge/candidates.jsonl --out outputs/redrob_submission.csv
```

Then validate:

```bash
python challenge_raw/'[PUB] India_runs_data_and_ai_challenge'/India_runs_data_and_ai_challenge/validate_submission.py outputs/redrob_submission.csv
```

See `ARCHITECTURE.md` for dataset analysis, signal design, and justification.
