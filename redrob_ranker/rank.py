#!/usr/bin/env python3
"""
CPU-only evidence ranker for the Redrob Data and AI Challenge.

The model is intentionally not a resume parser. It builds recruiter-facing
evidence from structured candidate fields, scores fit for the specific JD, and
outputs the top 100 with grounded reasons.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any


TODAY = date(2026, 6, 6)

SERVICE_COMPANIES = {
    "tcs",
    "infosys",
    "wipro",
    "accenture",
    "cognizant",
    "capgemini",
    "hcl",
    "tech mahindra",
    "mindtree",
    "mphasis",
}

PRODUCT_COMPANIES = {
    "swiggy",
    "razorpay",
    "cred",
    "zomato",
    "flipkart",
    "meesho",
    "inmobi",
    "nykaa",
    "byju's",
    "policybazaar",
    "ola",
    "zoho",
    "vedantu",
    "paytm",
    "unacademy",
    "pharmeasy",
    "upgrad",
    "freshworks",
    "phonepe",
    "dream11",
    "genpact ai",
    "glance",
    "rephrase.ai",
    "aganitha",
    "niramai",
    "saarthi.ai",
    "sarvam ai",
    "mad street den",
    "observe.ai",
    "krutrim",
    "wysa",
    "haptik",
    "verloop.io",
    "yellow.ai",
    "locobuzz",
    "google",
    "netflix",
    "amazon",
    "salesforce",
    "uber",
    "meta",
    "adobe",
    "microsoft",
    "apple",
    "linkedin",
}

PRODUCT_INDUSTRIES = {
    "ai/ml",
    "ai services",
    "conversational ai",
    "voice ai",
    "healthtech ai",
    "saas",
    "fintech",
    "food delivery",
    "e-commerce",
    "edtech",
    "adtech",
    "internet",
    "transportation",
    "gaming",
    "healthtech",
    "media",
    "software",
}

TITLE_SCORES = {
    "senior ai engineer": 1.0,
    "senior machine learning engineer": 0.98,
    "staff machine learning engineer": 0.98,
    "senior nlp engineer": 0.96,
    "lead ai engineer": 0.95,
    "senior applied scientist": 0.93,
    "recommendation systems engineer": 0.92,
    "search engineer": 0.91,
    "machine learning engineer": 0.88,
    "applied ml engineer": 0.88,
    "ai engineer": 0.86,
    "nlp engineer": 0.84,
    "ml engineer": 0.78,
    "senior software engineer (ml)": 0.76,
    "data scientist": 0.72,
    "senior data scientist": 0.72,
    "ai specialist": 0.66,
    "ai research engineer": 0.58,
    "computer vision engineer": 0.48,
    "senior data engineer": 0.46,
    "data engineer": 0.42,
    "backend engineer": 0.40,
    "analytics engineer": 0.36,
    "senior software engineer": 0.34,
    "software engineer": 0.30,
    "devops engineer": 0.24,
    "cloud engineer": 0.22,
    "full stack developer": 0.20,
}

IRRELEVANT_TITLE_WORDS = {
    "marketing",
    "sales",
    "accountant",
    "civil",
    "mechanical",
    "graphic",
    "content",
    "customer support",
    "hr manager",
    "operations manager",
    "project manager",
    "business analyst",
}

TARGET_CITY_SCORES = {
    "pune, maharashtra": 1.00,
    "noida, uttar pradesh": 1.00,
    "gurgaon, haryana": 0.94,
    "delhi, delhi": 0.92,
    "hyderabad, telangana": 0.90,
    "mumbai, maharashtra": 0.88,
    "bangalore, karnataka": 0.86,
    "chennai, tamil nadu": 0.72,
    "kolkata, west bengal": 0.66,
}

SKILL_WEIGHTS = {
    "information retrieval": 1.30,
    "semantic search": 1.28,
    "vector search": 1.25,
    "embeddings": 1.20,
    "sentence transformers": 1.15,
    "bm25": 1.15,
    "learning to rank": 1.18,
    "recommendation systems": 1.15,
    "rag": 1.10,
    "llms": 1.00,
    "nlp": 1.00,
    "faiss": 1.00,
    "pinecone": 0.98,
    "weaviate": 0.94,
    "qdrant": 0.94,
    "milvus": 0.90,
    "opensearch": 0.90,
    "elasticsearch": 0.88,
    "python": 1.00,
    "pytorch": 0.90,
    "tensorflow": 0.82,
    "scikit-learn": 0.78,
    "xgboost": 0.76,
    "lightgbm": 0.74,
    "fine-tuning llms": 0.78,
    "lora": 0.70,
    "qlora": 0.70,
    "peft": 0.66,
    "mlops": 0.70,
    "mlflow": 0.58,
    "kubeflow": 0.54,
    "bentoml": 0.52,
    "hugging face transformers": 0.66,
    "docker": 0.46,
    "kubernetes": 0.50,
    "fastapi": 0.42,
    "spark": 0.38,
    "airflow": 0.34,
    "kafka": 0.34,
    "feature engineering": 0.42,
    "data pipelines": 0.30,
}

IRRELEVANT_SKILLS = {
    "marketing",
    "seo",
    "sales",
    "accounting",
    "tally",
    "photoshop",
    "illustrator",
    "figma",
    "content writing",
    "sap",
    "six sigma",
}

PROFICIENCY = {
    "beginner": 0.25,
    "intermediate": 0.52,
    "advanced": 0.82,
    "expert": 1.00,
}

DEGREE_FIELD_WEIGHTS = {
    "artificial intelligence": 1.00,
    "machine learning": 0.96,
    "data science": 0.92,
    "computer science": 0.86,
    "computer engineering": 0.82,
    "information technology": 0.72,
    "mathematics": 0.55,
    "statistics": 0.55,
}

TIER_WEIGHTS = {
    "tier_1": 1.00,
    "tier_2": 0.72,
    "tier_3": 0.38,
    "tier_4": 0.14,
    "unknown": 0.20,
}

EVIDENCE_PATTERNS = {
    "hybrid retrieval": re.compile(r"\bhybrid retrieval\b", re.I),
    "embedding retrieval": re.compile(r"\bembedding[- ]based retrieval\b|\bdense retrieval\b|\bvector recall\b", re.I),
    "ranking system": re.compile(r"\branking pipeline\b|\branking system\b|\branking layer\b|\blearning-to-rank\b", re.I),
    "recommendation system": re.compile(r"\brecommendation system\b|\brecommender system\b|\brecommendations-heavy\b", re.I),
    "candidate matching": re.compile(r"\bcandidate[- ]jd matching\b|\brecruiter-facing search\b|\bcandidate profiles\b", re.I),
    "evaluation framework": re.compile(r"\bndcg\b|\bmrr\b|\brecall@k\b|\boffline-online\b|\bevaluation harness\b|\bevaluation framework\b|\ba/b test\b|\bab test\b", re.I),
    "production shipping": re.compile(r"\bshipped\b|\bdeployed\b|\bproduction\b|\blive users\b|\blive engagement\b", re.I),
    "scale": re.compile(r"\b\d+[mk]\+?\b|\bqps\b|\bp95\b|\blatency\b|\bsub-\d+ms\b", re.I),
    "llm fine tuning": re.compile(r"\bfine-tun(?:ed|ing)\b|\blora\b|\bqlora\b|\bpeft\b", re.I),
    "product judgment": re.compile(r"\bpm\b|\bproduct\b|\buser retention\b|\bengagement metrics\b|\bconversion\b|\bfeedback loop\b", re.I),
}

BAD_PATTERNS = {
    "tool-only AI exposure": re.compile(r"\bchatgpt\b|\bproductivity and content creation\b|\bai tools could augment\b", re.I),
    "consulting-only signal": re.compile(r"\bconsulting firm\b|\bstrategy advisory\b|\bdigital transformation strategy\b", re.I),
    "pure research signal": re.compile(r"\bacademic lab\b|\bresearch-only\b|\bpure research\b", re.I),
    "cv/speech without IR": re.compile(r"\bcomputer vision\b|\bimage classification\b|\bspeech recognition\b|\btts\b|\brobotics\b", re.I),
}


def open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def norm(value: Any) -> str:
    return str(value or "").strip().lower()


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def safe_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def role_text(candidate: dict[str, Any]) -> str:
    profile = candidate["profile"]
    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_industry", ""),
    ]
    for role in candidate.get("career_history", []):
        parts.extend(
            [
                role.get("title", ""),
                role.get("industry", ""),
                role.get("description", ""),
            ]
        )
    return " ".join(parts)


def title_score(title: str) -> float:
    title_l = norm(title)
    if title_l in TITLE_SCORES:
        return TITLE_SCORES[title_l]
    for phrase, score in TITLE_SCORES.items():
        if phrase in title_l:
            return score
    return 0.0


def is_irrelevant_title(title: str) -> bool:
    title_l = norm(title)
    return any(word in title_l for word in IRRELEVANT_TITLE_WORDS)


def experience_score(years: float) -> float:
    if 5.0 <= years <= 9.0:
        return 1.0
    if 4.0 <= years < 5.0 or 9.0 < years <= 10.5:
        return 0.78
    if 3.0 <= years < 4.0 or 10.5 < years <= 12.0:
        return 0.48
    if 12.0 < years <= 14.0:
        return 0.22
    return 0.10


def location_score(profile: dict[str, Any], signals: dict[str, Any]) -> float:
    country = norm(profile.get("country"))
    loc = norm(profile.get("location"))
    if country != "india":
        return 0.14 if signals.get("willing_to_relocate") else 0.08
    base = TARGET_CITY_SCORES.get(loc, 0.58)
    if signals.get("willing_to_relocate") and base < 0.92:
        base += 0.10
    return clamp(base)


def education_score(candidate: dict[str, Any]) -> float:
    best = 0.0
    for edu in candidate.get("education", []):
        field = norm(edu.get("field_of_study"))
        field_score = 0.0
        for key, weight in DEGREE_FIELD_WEIGHTS.items():
            if key in field:
                field_score = max(field_score, weight)
        tier_score = TIER_WEIGHTS.get(norm(edu.get("tier")), 0.20)
        best = max(best, 0.62 * field_score + 0.38 * tier_score)
    return clamp(best)


def product_score(candidate: dict[str, Any]) -> tuple[float, list[str], bool]:
    profile = candidate["profile"]
    career = candidate.get("career_history", [])
    companies = [norm(profile.get("current_company"))] + [norm(r.get("company")) for r in career]
    industries = [norm(profile.get("current_industry"))] + [norm(r.get("industry")) for r in career]
    current_company = norm(profile.get("current_company"))
    current_industry = norm(profile.get("current_industry"))

    product_companies = [c for c in companies if c in PRODUCT_COMPANIES]
    product_industries = [i for i in industries if i in PRODUCT_INDUSTRIES]
    service_companies = [c for c in companies if c in SERVICE_COMPANIES]
    only_service = bool(companies) and all(c in SERVICE_COMPANIES for c in companies if c)

    score = 0.18
    if product_companies:
        score += 0.38
    if current_company in PRODUCT_COMPANIES:
        score += 0.16
    if product_industries:
        score += 0.18
    if current_industry in PRODUCT_INDUSTRIES:
        score += 0.08
    if current_company in SERVICE_COMPANIES:
        score -= 0.12
    if only_service:
        score -= 0.22

    labels = []
    if product_companies:
        labels.append(product_companies[0])
    if product_industries:
        labels.append(product_industries[0])
    if service_companies and not product_companies:
        labels.append("service-heavy career")
    return clamp(score), labels[:2], only_service


def skill_score(candidate: dict[str, Any]) -> tuple[float, list[str], dict[str, float], int]:
    signals = candidate["redrob_signals"]
    assessments = {norm(k): float(v) for k, v in signals.get("skill_assessment_scores", {}).items()}
    points = 0.0
    hits: list[tuple[float, str]] = []
    irrelevant = 0
    details: dict[str, float] = {}

    for skill in candidate.get("skills", []):
        name = str(skill.get("name", ""))
        key = norm(name)
        if key in IRRELEVANT_SKILLS:
            irrelevant += 1
        weight = SKILL_WEIGHTS.get(key)
        if not weight:
            continue
        prof = PROFICIENCY.get(norm(skill.get("proficiency")), 0.35)
        duration = float(skill.get("duration_months") or 0)
        duration_factor = 0.45 + 0.55 * math.sqrt(clamp(duration / 60.0))
        endorsements = float(skill.get("endorsements") or 0)
        endorse_factor = 0.82 + 0.18 * clamp(math.log1p(endorsements) / math.log1p(60))
        assess_bonus = 0.0
        if key in assessments:
            assess_bonus = 0.08 * clamp((assessments[key] - 50.0) / 35.0)
        contribution = weight * prof * duration_factor * endorse_factor + assess_bonus
        points += contribution
        details[name] = contribution
        hits.append((contribution, name))

    hits.sort(reverse=True)
    score = clamp(points / 7.2)
    return score, [name for _, name in hits[:5]], details, irrelevant


def evidence_score(text: str, title_fit: float, bad_title: bool) -> tuple[float, list[str], dict[str, bool]]:
    hits: dict[str, bool] = {}
    for label, pattern in EVIDENCE_PATTERNS.items():
        hits[label] = bool(pattern.search(text))

    score = 0.0
    if re.search(r"\bsenior ai engineer with\b", text, re.I) and title_fit >= 0.70:
        score += 0.34
    if hits["hybrid retrieval"]:
        score += 0.16
    if hits["embedding retrieval"]:
        score += 0.13
    if hits["ranking system"]:
        score += 0.15
    if hits["recommendation system"]:
        score += 0.12
    if hits["candidate matching"]:
        score += 0.11
    if hits["evaluation framework"]:
        score += 0.15
    if hits["production shipping"]:
        score += 0.09
    if hits["scale"]:
        score += 0.08
    if hits["llm fine tuning"]:
        score += 0.06
    if hits["product judgment"]:
        score += 0.05

    if title_fit < 0.30:
        score = min(score, 0.24)
    elif title_fit < 0.55:
        score = min(score, 0.55)
    if bad_title:
        score = min(score, 0.22)

    labels = [label for label, present in hits.items() if present]
    return clamp(score), labels[:5], hits


def behavior_score(signals: dict[str, Any]) -> tuple[float, list[str], list[str]]:
    last_active = safe_date(signals.get("last_active_date"))
    if last_active:
        days = (TODAY - last_active).days
    else:
        days = 999

    if days <= 21:
        recency = 1.0
    elif days <= 60:
        recency = 0.82
    elif days <= 120:
        recency = 0.58
    elif days <= 180:
        recency = 0.36
    else:
        recency = 0.16

    response = clamp(float(signals.get("recruiter_response_rate") or 0))
    response_hours = float(signals.get("avg_response_time_hours") or 999)
    response_speed = clamp(1.0 - response_hours / 240.0)
    notice = int(signals.get("notice_period_days") or 180)
    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.78
    elif notice <= 90:
        notice_score = 0.50
    elif notice <= 120:
        notice_score = 0.28
    else:
        notice_score = 0.12

    saved = math.log1p(float(signals.get("saved_by_recruiters_30d") or 0)) / math.log1p(30)
    views = math.log1p(float(signals.get("profile_views_received_30d") or 0)) / math.log1p(150)
    search = math.log1p(float(signals.get("search_appearance_30d") or 0)) / math.log1p(500)
    social = clamp((saved + views + search) / 3.0)

    interview = clamp(float(signals.get("interview_completion_rate") or 0))
    offer_raw = float(signals.get("offer_acceptance_rate") or -1)
    offer = 0.45 if offer_raw < 0 else clamp(offer_raw)
    verified = 0.0
    verified += 0.34 if signals.get("verified_email") else 0.0
    verified += 0.34 if signals.get("verified_phone") else 0.0
    verified += 0.32 if signals.get("linkedin_connected") else 0.0
    github_raw = float(signals.get("github_activity_score") or -1)
    github = 0.30 if github_raw < 0 else clamp(github_raw / 80.0)

    open_work = 1.0 if signals.get("open_to_work_flag") else 0.45

    score = (
        0.19 * recency
        + 0.19 * response
        + 0.11 * response_speed
        + 0.13 * notice_score
        + 0.12 * social
        + 0.08 * interview
        + 0.06 * offer
        + 0.06 * verified
        + 0.04 * github
        + 0.02 * open_work
    )

    positives: list[str] = []
    concerns: list[str] = []
    if response >= 0.75:
        positives.append(f"{response:.2f} recruiter response rate")
    elif response < 0.25:
        concerns.append(f"low response rate {response:.2f}")
    if days <= 45:
        positives.append("recently active")
    elif days > 150:
        concerns.append("stale platform activity")
    if notice <= 30:
        positives.append(f"{notice}-day notice")
    elif notice >= 120:
        concerns.append(f"{notice}-day notice")
    if signals.get("open_to_work_flag"):
        positives.append("open to work")
    else:
        concerns.append("not marked open to work")
    return clamp(score), positives[:3], concerns[:3]


def consistency_penalty(candidate: dict[str, Any], skill_details: dict[str, float]) -> tuple[float, list[str]]:
    profile = candidate["profile"]
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    text = role_text(candidate)
    penalty = 0.0
    flags: list[str] = []

    expert_zero = [
        str(s.get("name"))
        for s in skills
        if norm(s.get("proficiency")) == "expert" and int(s.get("duration_months") or 0) == 0
    ]
    expert_short = [
        str(s.get("name"))
        for s in skills
        if norm(s.get("proficiency")) == "expert" and int(s.get("duration_months") or 0) < 12
    ]
    if expert_zero:
        penalty += 0.52
        flags.append("expert skill with zero duration")
    elif len(expert_short) >= 3:
        penalty += 0.32
        flags.append("multiple expert skills with short duration")

    total_months = sum(int(role.get("duration_months") or 0) for role in career)
    yoe_months = float(profile.get("years_of_experience") or 0) * 12.0
    if total_months > yoe_months + 48 or yoe_months > total_months + 60:
        penalty += 0.24
        flags.append("career timeline mismatch")

    summary = str(profile.get("summary", ""))
    mentioned_years = re.findall(r"([0-9]+(?:\.[0-9]+)?)\+? years? of", summary, flags=re.I)
    if mentioned_years:
        try:
            closest = min(abs(float(v) - float(profile.get("years_of_experience") or 0)) for v in mentioned_years)
            if closest >= 3.0:
                penalty += 0.32
                flags.append("profile years conflict with summary")
        except ValueError:
            pass

    if career:
        current = career[0]
        if current.get("is_current") and norm(current.get("title")) != norm(profile.get("current_title")):
            penalty += 0.14
            flags.append("current title mismatch")
        if norm(current.get("company")) != norm(profile.get("current_company")):
            penalty += 0.12
            flags.append("current company mismatch")

    if BAD_PATTERNS["pure research signal"].search(text):
        penalty += 0.20
        flags.append("pure research signal")

    return penalty, flags[:3]


def bad_pattern_penalty(text: str, title_fit: float, bad_title: bool, only_service: bool) -> tuple[float, list[str]]:
    penalty = 0.0
    flags: list[str] = []
    if BAD_PATTERNS["tool-only AI exposure"].search(text) and title_fit < 0.50:
        penalty += 0.26
        flags.append("tool-only AI exposure")
    if BAD_PATTERNS["consulting-only signal"].search(text) and title_fit < 0.55:
        penalty += 0.12
        flags.append("consulting-heavy AI exposure")
    if BAD_PATTERNS["cv/speech without IR"].search(text) and title_fit < 0.65 and "information retrieval" not in norm(text):
        penalty += 0.10
        flags.append("CV/speech focus without IR evidence")
    if only_service and title_fit < 0.70:
        penalty += 0.12
        flags.append("service-only career")
    if bad_title:
        penalty += 0.28
        flags.append("irrelevant current title")
    return penalty, flags[:4]


def top_company_names(candidate: dict[str, Any]) -> list[str]:
    names = []
    for role in candidate.get("career_history", []):
        company = str(role.get("company", ""))
        if norm(company) in PRODUCT_COMPANIES and company not in names:
            names.append(company)
    current = str(candidate["profile"].get("current_company", ""))
    if norm(current) in PRODUCT_COMPANIES and current not in names:
        names.insert(0, current)
    return names[:2]


def score_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    profile = candidate["profile"]
    signals = candidate["redrob_signals"]
    text = role_text(candidate)
    title_fit = title_score(profile.get("current_title", ""))
    bad_title = is_irrelevant_title(profile.get("current_title", ""))
    exp_fit = experience_score(float(profile.get("years_of_experience") or 0))
    loc_fit = location_score(profile, signals)
    edu_fit = education_score(candidate)
    prod_fit, product_labels, only_service = product_score(candidate)
    skills_fit, skills_hits, skill_details, irrelevant_skill_count = skill_score(candidate)
    evid_fit, evidence_labels, evidence_hits = evidence_score(text, title_fit, bad_title)
    behavior_fit, behavior_pos, behavior_concerns = behavior_score(signals)
    consistency_pen, consistency_flags = consistency_penalty(candidate, skill_details)
    pattern_pen, pattern_flags = bad_pattern_penalty(text, title_fit, bad_title, only_service)

    irrelevant_skill_penalty = 0.03 * min(irrelevant_skill_count, 5) if title_fit < 0.60 else 0.0
    logistics_penalty = 0.0
    if norm(profile.get("country")) != "india":
        logistics_penalty += 0.18 if signals.get("willing_to_relocate") else 0.28
    notice = int(signals.get("notice_period_days") or 180)
    if notice >= 150:
        logistics_penalty += 0.08
    elif notice >= 120:
        logistics_penalty += 0.05
    response_rate = float(signals.get("recruiter_response_rate") or 0.0)
    if response_rate < 0.15:
        logistics_penalty += 0.06
    last_active = safe_date(signals.get("last_active_date"))
    if last_active and (TODAY - last_active).days > 180:
        logistics_penalty += 0.08
    if not signals.get("open_to_work_flag") and response_rate < 0.30:
        logistics_penalty += 0.04

    penalty = consistency_pen + pattern_pen + irrelevant_skill_penalty + logistics_penalty

    base = (
        0.255 * title_fit
        + 0.285 * evid_fit
        + 0.135 * skills_fit
        + 0.095 * exp_fit
        + 0.085 * prod_fit
        + 0.070 * loc_fit
        + 0.045 * edu_fit
        + 0.030 * min(1.0, float(signals.get("github_activity_score") or -1) / 80.0 if float(signals.get("github_activity_score") or -1) >= 0 else 0.30)
    )
    behavior_multiplier = 0.82 + 0.31 * behavior_fit
    raw_score = base * behavior_multiplier - penalty

    return {
        "candidate": candidate,
        "raw_score": raw_score,
        "features": {
            "title_fit": title_fit,
            "experience": exp_fit,
            "location": loc_fit,
            "education": edu_fit,
            "product": prod_fit,
            "skills": skills_fit,
            "evidence": evid_fit,
            "behavior": behavior_fit,
            "penalty": penalty,
            "skills_hits": skills_hits,
            "evidence_labels": evidence_labels,
            "evidence_hits": evidence_hits,
            "product_labels": product_labels,
            "company_names": top_company_names(candidate),
            "behavior_pos": behavior_pos,
            "behavior_concerns": behavior_concerns,
            "risk_flags": consistency_flags + pattern_flags,
        },
    }


def build_reason(scored: dict[str, Any]) -> str:
    candidate = scored["candidate"]
    profile = candidate["profile"]
    features = scored["features"]
    title = profile.get("current_title", "Candidate")
    years = float(profile.get("years_of_experience") or 0)

    evidence_bits = []
    hits = features["evidence_hits"]
    if hits.get("hybrid retrieval") or hits.get("embedding retrieval"):
        evidence_bits.append("retrieval/vector search")
    if hits.get("ranking system"):
        evidence_bits.append("ranking or LTR")
    if hits.get("recommendation system"):
        evidence_bits.append("recommendation systems")
    if hits.get("evaluation framework"):
        evidence_bits.append("NDCG/MRR/A/B evaluation")
    if hits.get("llm fine tuning"):
        evidence_bits.append("LLM fine-tuning")
    if hits.get("scale"):
        evidence_bits.append("scale/latency work")

    skill_bits = features["skills_hits"][:3]
    company_bits = features["company_names"]
    behavior_pos = features["behavior_pos"]
    concerns = []
    concerns.extend(features["behavior_concerns"][:2])
    if features["location"] < 0.25:
        concerns.append("outside India")
    if features["experience"] < 0.50:
        concerns.append("outside ideal 5-9 year band")
    concerns.extend(features["risk_flags"][:1])

    sentence1 = f"{title} with {years:.1f} yrs"
    if company_bits:
        sentence1 += f" across {', '.join(company_bits)}"
    if evidence_bits:
        sentence1 += f"; evidence of {', '.join(evidence_bits[:3])}"
    else:
        sentence1 += "; profile is closer to adjacent ML/data engineering than exact ranking ownership"
    sentence1 += "."

    sentence2_parts = []
    if skill_bits:
        sentence2_parts.append("Key skills: " + ", ".join(skill_bits))
    if behavior_pos:
        sentence2_parts.append("; ".join(behavior_pos[:2]))
    if concerns:
        sentence2_parts.append("concern: " + ", ".join(dict.fromkeys(concerns[:3])))
    if not sentence2_parts:
        sentence2_parts.append("No major availability concern found in Redrob signals")
    sentence2 = "; ".join(sentence2_parts) + "."
    return f"{sentence1} {sentence2}"


def load_and_score(path: Path) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    with open_jsonl(path) as f:
        for line in f:
            if not line.strip():
                continue
            candidate = json.loads(line)
            scored.append(score_candidate(candidate))
    scored.sort(key=lambda item: (-item["raw_score"], item["candidate"]["candidate_id"]))
    return scored


def write_submission(scored: list[dict[str, Any]], out_path: Path, top_k: int = 100) -> None:
    top = scored[:top_k]
    raw_scores = [item["raw_score"] for item in top]
    hi = max(raw_scores)
    lo = min(raw_scores)
    span = max(hi - lo, 1e-9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        prev = 1.0
        for idx, item in enumerate(top, start=1):
            normalized = 0.62 + 0.36 * ((item["raw_score"] - lo) / span)
            normalized -= idx * 0.000001
            normalized = min(prev - 0.000001, normalized) if idx > 1 else min(0.999999, normalized)
            prev = normalized
            writer.writerow(
                [
                    item["candidate"]["candidate_id"],
                    idx,
                    f"{normalized:.6f}",
                    build_reason(item),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the Senior AI Engineer JD.")
    parser.add_argument("--candidates", required=True, type=Path, help="Path to candidates.jsonl or candidates.jsonl.gz")
    parser.add_argument("--out", required=True, type=Path, help="Output submission CSV path")
    parser.add_argument("--top-k", type=int, default=100, help="Number of candidates to write")
    args = parser.parse_args()

    scored = load_and_score(args.candidates)
    write_submission(scored, args.out, args.top_k)


if __name__ == "__main__":
    main()
