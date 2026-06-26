# AI Resume Ranker

This repository contains our solution for the **IndiaRun Data and AI Challenge**. The system ranks candidate profiles based on a Senior AI Engineer job description, balancing both implicit heuristic behavioral signals and deep semantic TF-IDF based matching.

## Key Architecture Choices

Recruiters miss candidates when relying solely on keyword filters. We built a system that emulates a real recruiter while strictly adhering to the Hackathon constraints (<= 5 min CPU runtime, no external APIs).

1. **Honeypot Detection & Hard Filtering**: We explicitly detect trap candidates (e.g., claiming "expert" in a skill with 0 duration) and filter candidates far outside the experience range or title relevance to reduce the semantic search space.
2. **5-Dimension Scoring Engine**:
    - **Skill Domain Match:** Maps candidate skills/experience against JD domains (Embeddings/Retrieval, Vector DBs, Ranking, Python ML, RecSys).
    - **Career Trajectory:** Penalizes title-chasers and purely consulting backgrounds; rewards product company experience.
    - **Behavioral Signals:** Rewards candidates with fast recruiter response rates, recent platform activity, and short notice periods.
    - **Education & Certs:** Evaluates degree relevancy and institution tier.
    - **Location Fit:** Evaluates location preferences vs. JD target cities.
3. **Semantic Re-ranking**: Uses a highly efficient pure-Python TF-IDF and Cosine Similarity engine to map the candidate's career descriptions to the deep technical requirements.

## How to Run

Because efficiency and minimal dependencies are crucial, our pipeline runs entirely on **pure Python (Standard Library)**. No heavy `pip install` required!

```bash
python rank.py --candidates path/to/candidates.jsonl --out submission.csv
```

### Validate the Output
Once `submission.csv` is generated, the pipeline automatically runs the validation script provided in the dataset to confirm compliance with the 100-row ranking specification.

```bash
python validate_submission.py submission.csv
```
