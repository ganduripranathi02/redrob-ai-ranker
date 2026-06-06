# Redrob AI Hiring Intelligence System

## Dataset structure

- `candidates.jsonl`: 100,000 candidate records. Each row has `candidate_id`, `profile`, `career_history`, `education`, `skills`, optional certifications/languages, and `redrob_signals`.
- `candidate_schema.json`: JSON schema for every field.
- `job_description.docx`: target role, Senior AI Engineer on Redrob's founding AI team.
- `redrob_signals_doc.docx`: explains 23 behavioral signals.
- `submission_spec.docx`: top 100 only, CSV columns `candidate_id,rank,score,reasoning`, CPU-only, no network, 5 minute ranking limit, honeypot disqualification.
- `sample_submission.csv`: format reference only, not a quality baseline.

## Useful signals

The best signals are not flat resume keywords. They are field-aware evidence:

- Role fit: current title, seniority, whether the current role is AI/ML/search/recommendation/ranking rather than unrelated business functions.
- Career evidence: shipped retrieval, ranking, recommendation, vector search, LTR, RAG, NDCG/MRR/A/B evaluation, latency, scale, production ownership.
- Company and domain: product companies, AI-native companies, marketplace/search products, HR/recruiting context, service-only career risk.
- Skill credibility: relevant skill name plus proficiency, duration, endorsements, and Redrob assessment scores. Skills are supporting evidence unless career text corroborates them.
- Experience: 5-9 years ideal, with 6-8 years strongest. Outside the range is allowed only when other evidence is exceptional.
- Location/logistics: Pune/Noida strongest, then Delhi NCR, Hyderabad, Mumbai, Bangalore. India and relocation willingness matter.
- Behavioral availability: last active, open to work, recruiter response rate, response time, notice period, saved-by-recruiters, interview completion, offer acceptance, verification, GitHub activity.
- Risk and honeypot checks: expert skills with zero duration, profile/career duration mismatch, summary years conflicting with profile years, irrelevant titles with AI keyword stuffing, tool-only ChatGPT exposure, pure research or consulting-heavy signals.

## Architecture choice

The ranking step uses a deterministic evidence graph rather than hosted LLM calls or a vector database. Each candidate is converted into recruiter-readable evidence nodes:

- `role_node`: current title and seniority fit.
- `system_evidence_node`: production retrieval/ranking/recommendation/evaluation evidence.
- `skill_node`: credibility-weighted skill cluster.
- `company_node`: product-company and service-only context.
- `logistics_node`: location, notice, work mode, relocation.
- `behavior_node`: actual Redrob availability and trust signals.
- `risk_node`: consistency and honeypot flags.

The final score is a calibrated weighted model:

1. Role/title and career evidence dominate.
2. Skills help only when credible.
3. Behavioral signals act as a multiplier, because availability changes hireability.
4. Honeypot and mismatch signals are penalties.
5. Reasons are generated from the same evidence used for scoring.

## Why this should beat ATS keyword matching

ATS keyword matching would over-rank candidates who list RAG, vector search, or LangChain without having owned production systems. This system requires coherent evidence across title, work history, company context, skills, and behavior. It can reward a plain-language candidate who built a real recommendation or search system, and it down-weights a keyword-heavy Marketing Manager or stale profile. That aligns with the JD's explicit warning and with the hidden honeypot design.

## Reproduce command

```bash
python redrob_ranker/rank.py --candidates challenge_raw/'[PUB] India_runs_data_and_ai_challenge'/India_runs_data_and_ai_challenge/candidates.jsonl --out outputs/redrob_submission.csv
```
