#!/usr/bin/env python3
"""
AI Resume Ranker - Intelligent Candidate Discovery & Ranking Pipeline
=====================================================================
Multi-stage ranking system that emulates expert recruiter judgment.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import json
import csv
import re
import math
import argparse
import sys
from datetime import datetime, date
from collections import Counter

# ===========================================================================
# JD CONFIGURATION — Extracted from the job description
# ===========================================================================
JD_CONFIG = {
    "title": "Senior AI Engineer — Founding Team",
    "company": "Redrob AI",
    "location_preferences": ["pune", "noida", "delhi", "ncr", "mumbai", "hyderabad", "bangalore", "bengaluru"],
    "country": "india",
    "experience_range": (4, 12),  # sweet spot 5-9 but we allow some flexibility
    "ideal_experience_range": (5, 9),

    # Hard-required skills (from JD "Things you absolutely need")
    "must_have_skill_domains": {
        "embeddings_retrieval": [
            "embedding", "sentence-transformer", "bge", "e5", "openai embedding",
            "dense retrieval", "semantic search", "vector search", "retrieval",
            "rag", "retrieval augmented"
        ],
        "vector_databases": [
            "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
            "elasticsearch", "vector database", "vector db", "hybrid search",
            "annoy", "hnsw", "chromadb"
        ],
        "ranking_evaluation": [
            "ndcg", "mrr", "map", "ranking", "learning to rank", "reranking",
            "re-ranking", "a/b test", "evaluation framework", "offline eval",
            "click-through", "relevance"
        ],
        "python_ml": [
            "python", "pytorch", "tensorflow", "scikit-learn", "sklearn",
            "huggingface", "transformers"
        ],
        "recommendation_search": [
            "recommendation", "recommender", "recsys", "collaborative filtering",
            "content-based", "search engine", "information retrieval",
            "candidate ranking", "talent matching"
        ]
    },

    # Nice-to-have skills
    "nice_to_have_domains": {
        "llm_finetuning": ["lora", "qlora", "peft", "fine-tuning", "fine tuning", "instruction tuning", "rlhf"],
        "learning_to_rank": ["xgboost", "lightgbm", "catboost", "lambdamart", "listwise", "pairwise"],
        "distributed_systems": ["kubernetes", "docker", "distributed", "microservices", "kafka", "spark"],
        "open_source": ["open source", "github", "contributor", "pull request"]
    },

    # Anti-patterns (from JD "Things we explicitly do NOT want")
    "consulting_firms": [
        "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
        "capgemini", "tech mahindra", "hcl", "hcl technologies", "mindtree",
        "mphasis", "ltimindtree", "l&t infotech", "persistent systems"
    ],

    # Non-technical titles to hard-reject
    "reject_titles": [
        "hr manager", "human resources", "marketing manager", "sales executive",
        "accountant", "content writer", "graphic designer", "civil engineer",
        "mechanical engineer", "operations manager", "customer support",
        "recruiter", "procurement", "supply chain"
    ],

    # Relevant technical titles
    "relevant_titles": [
        "ai engineer", "ml engineer", "machine learning", "data scientist",
        "software engineer", "backend engineer", "nlp engineer", "search engineer",
        "recommendation engineer", "applied scientist", "research engineer",
        "platform engineer", "senior engineer", "staff engineer", "tech lead",
        "principal engineer", "deep learning", "data engineer"
    ],

    # Vision/speech/robotics — JD says NOT a fit without NLP/IR
    "non_nlp_domains": [
        "computer vision", "image classification", "object detection", "speech",
        "robotics", "autonomous", "self-driving", "lidar", "slam"
    ],

    # Notice period constraints
    "ideal_notice_days": 30,
    "max_acceptable_notice_days": 90,
}


# ===========================================================================
# HONEYPOT DETECTION
# ===========================================================================
def detect_honeypot(candidate):
    """
    Detect candidates with subtly impossible profiles.
    Returns True if the candidate is likely a honeypot.
    """
    flags = 0

    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    yoe = profile.get("years_of_experience", 0)

    # Check 1: Expert in too many skills with 0 duration
    zero_duration_experts = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0
    )
    if zero_duration_experts >= 3:
        flags += 2

    # Check 2: Total career duration doesn't match years_of_experience
    total_career_months = sum(job.get("duration_months", 0) for job in career)
    if yoe > 0 and total_career_months > 0:
        career_years = total_career_months / 12.0
        if career_years > yoe * 1.8 or career_years < yoe * 0.3:
            flags += 1

    # Check 3: Skill duration exceeds total experience
    for s in skills:
        skill_months = s.get("duration_months", 0)
        if skill_months > (yoe * 12 + 24):  # Allow 2 year buffer
            flags += 1
            break

    # Check 4: Too many expert skills with 0 endorsements
    expert_zero_endorse = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("endorsements", 0) == 0
    )
    if expert_zero_endorse >= 4:
        flags += 1

    # Check 5: Assessment scores contradict proficiency claims
    assessments = signals.get("skill_assessment_scores", {})
    for s in skills:
        name = s.get("name", "")
        prof = s.get("proficiency", "")
        if name in assessments:
            score = assessments[name]
            if prof == "expert" and score < 30:
                flags += 1
            elif prof == "advanced" and score < 20:
                flags += 1

    return flags >= 2


# ===========================================================================
# SKILL MATCHING ENGINE
# ===========================================================================
def match_skills_to_domains(skills_text, domains):
    """Count how many distinct domains are matched in the text."""
    text_lower = skills_text.lower()
    matched_domains = {}
    for domain_name, keywords in domains.items():
        matched_kws = [kw for kw in keywords if kw in text_lower]
        if matched_kws:
            matched_domains[domain_name] = matched_kws
    return matched_domains


def build_candidate_text(candidate):
    """Build a rich text representation for skill/domain matching."""
    parts = []
    profile = candidate.get("profile", {})
    parts.append(str(profile.get("headline", "")))
    parts.append(str(profile.get("summary", "")))
    parts.append(str(profile.get("current_title", "")))
    parts.append(str(profile.get("current_industry", "")))

    for job in candidate.get("career_history", []):
        parts.append(str(job.get("title", "")))
        parts.append(str(job.get("description", "")))
        parts.append(str(job.get("industry", "")))

    for s in candidate.get("skills", []):
        parts.append(str(s.get("name", "")))

    for cert in candidate.get("certifications", []):
        parts.append(str(cert.get("name", "")))

    return " ".join(parts)


# ===========================================================================
# SCORING ENGINE — Multi-dimensional weighted scoring
# ===========================================================================
def score_candidate(candidate, jd):
    """
    Compute a composite score (0-100) and generate reasoning.
    Returns (score, reasoning_string, dimension_scores).
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])
    signals = candidate.get("redrob_signals", {})
    certs = candidate.get("certifications", [])

    reasons = []
    dimensions = {}

    full_text = build_candidate_text(candidate)

    # -----------------------------------------------------------------------
    # DIMENSION 1: SKILL-DOMAIN MATCH (0-30 points)
    # -----------------------------------------------------------------------
    must_have_matches = match_skills_to_domains(full_text, jd["must_have_skill_domains"])
    nice_to_have_matches = match_skills_to_domains(full_text, jd["nice_to_have_domains"])

    # Each must-have domain matched = 6 points (5 domains * 6 = 30 max)
    skill_score = len(must_have_matches) * 6
    skill_score += min(len(nice_to_have_matches) * 2, 6)  # up to 6 bonus for nice-to-haves
    skill_score = min(skill_score, 30)

    if must_have_matches:
        domain_names = list(must_have_matches.keys())
        reasons.append(f"Matches {len(must_have_matches)}/5 core domains ({', '.join(d.replace('_', ' ') for d in domain_names[:3])})")
    else:
        reasons.append("No core AI/ML domain match in profile")

    dimensions["skill_match"] = skill_score

    # -----------------------------------------------------------------------
    # DIMENSION 2: CAREER TRAJECTORY (0-25 points)
    # -----------------------------------------------------------------------
    career_score = 0
    yoe = profile.get("years_of_experience", 0)
    curr_title = str(profile.get("current_title", "")).lower()

    # Experience range fit
    ideal_min, ideal_max = jd["ideal_experience_range"]
    exp_min, exp_max = jd["experience_range"]
    if ideal_min <= yoe <= ideal_max:
        career_score += 8
        reasons.append(f"{yoe:.1f} years experience (ideal range)")
    elif exp_min <= yoe <= exp_max:
        career_score += 5
        reasons.append(f"{yoe:.1f} years experience (acceptable range)")
    else:
        reasons.append(f"{yoe:.1f} years experience (outside target)")

    # Title relevance
    title_relevant = any(rt in curr_title for rt in jd["relevant_titles"])
    if title_relevant:
        career_score += 7
        reasons.append(f"Current title: {profile.get('current_title', 'N/A')}")

    # Product vs Consulting history
    all_companies = [str(job.get("company", "")).lower() for job in career]
    consulting_jobs = sum(
        1 for comp in all_companies
        if any(cf in comp for cf in jd["consulting_firms"])
    )
    total_jobs = len(career)
    has_product = total_jobs > consulting_jobs

    if consulting_jobs == total_jobs and total_jobs > 0:
        career_score -= 5
        reasons.append("Entire career in consulting/services firms")
    elif has_product:
        career_score += 5
        reasons.append("Has product company experience")

    # Job stability — JD penalizes title-chasers
    if total_jobs >= 4:
        avg_tenure = sum(job.get("duration_months", 0) for job in career) / total_jobs
        if avg_tenure < 15:
            career_score -= 3
            reasons.append(f"Short avg tenure ({avg_tenure:.0f} months) — possible job hopper")
        elif avg_tenure >= 24:
            career_score += 3
            reasons.append(f"Good tenure stability ({avg_tenure:.0f} months avg)")

    # Company size diversity (JD is a Series A startup)
    current_size = profile.get("current_company_size", "")
    if current_size in ["1-10", "11-50", "51-200"]:
        career_score += 2
        reasons.append("Experience at smaller/startup-sized companies")

    dimensions["career"] = max(0, min(career_score, 25))

    # -----------------------------------------------------------------------
    # DIMENSION 3: BEHAVIORAL / REDROB SIGNALS (0-25 points)
    # -----------------------------------------------------------------------
    behav_score = 0

    # Recruiter response rate
    resp_rate = signals.get("recruiter_response_rate", 0)
    if resp_rate >= 0.7:
        behav_score += 5
        reasons.append(f"High recruiter response rate ({resp_rate:.0%})")
    elif resp_rate < 0.2:
        behav_score -= 3
        reasons.append(f"Very low recruiter response rate ({resp_rate:.0%})")

    # Notice period
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        behav_score += 5
        reasons.append(f"Short notice period ({notice} days)")
    elif notice <= 60:
        behav_score += 2
    elif notice > 90:
        behav_score -= 3
        reasons.append(f"Long notice period ({notice} days)")

    # Platform activity / recency
    last_active = signals.get("last_active_date", "")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            days_since = (date.today() - la).days
            if days_since <= 30:
                behav_score += 4
                reasons.append("Active on platform in last 30 days")
            elif days_since <= 90:
                behav_score += 2
            elif days_since > 180:
                behav_score -= 3
                reasons.append(f"Inactive for {days_since} days")
        except ValueError:
            pass

    # Open to work
    if signals.get("open_to_work_flag", False):
        behav_score += 2

    # Interview completion rate
    interview_rate = signals.get("interview_completion_rate", 0)
    if interview_rate >= 0.8:
        behav_score += 2
    elif interview_rate < 0.4:
        behav_score -= 2
        reasons.append(f"Low interview completion rate ({interview_rate:.0%})")

    # GitHub activity
    github_score = signals.get("github_activity_score", -1)
    if github_score >= 50:
        behav_score += 3
        reasons.append(f"Strong GitHub activity (score: {github_score:.0f})")
    elif github_score >= 20:
        behav_score += 1

    # Profile completeness
    completeness = signals.get("profile_completeness_score", 0)
    if completeness >= 85:
        behav_score += 2
    elif completeness < 50:
        behav_score -= 1

    # Saved by recruiters (social proof)
    saved = signals.get("saved_by_recruiters_30d", 0)
    if saved >= 10:
        behav_score += 2
        reasons.append(f"Saved by {saved} recruiters in 30 days")

    # Verification signals
    verified_count = sum([
        signals.get("verified_email", False),
        signals.get("verified_phone", False),
        signals.get("linkedin_connected", False)
    ])
    if verified_count >= 3:
        behav_score += 1

    dimensions["behavioral"] = max(0, min(behav_score, 25))

    # -----------------------------------------------------------------------
    # DIMENSION 4: EDUCATION & CERTIFICATIONS (0-10 points)
    # -----------------------------------------------------------------------
    edu_score = 0
    best_tier = "unknown"
    for ed in education:
        tier = ed.get("tier", "unknown")
        field = str(ed.get("field_of_study", "")).lower()
        degree = str(ed.get("degree", "")).lower()

        if tier in ["tier_1", "tier_2"]:
            edu_score += 4 if tier == "tier_1" else 2
            best_tier = tier
        if any(f in field for f in ["computer", "information", "software", "data", "ai", "machine learning", "electronics"]):
            edu_score += 2
        if any(d in degree for d in ["m.tech", "ms", "m.s.", "phd", "m.e."]):
            edu_score += 2

    if certs:
        relevant_certs = [c for c in certs if any(kw in str(c.get("name", "")).lower()
            for kw in ["aws", "gcp", "azure", "ml", "ai", "data", "deep learning", "tensorflow", "python"])]
        edu_score += min(len(relevant_certs), 2)

    if best_tier != "unknown":
        reasons.append(f"Education: {best_tier.replace('_', ' ')}")

    dimensions["education"] = min(edu_score, 10)

    # -----------------------------------------------------------------------
    # DIMENSION 5: LOCATION FIT (0-10 points)
    # -----------------------------------------------------------------------
    loc_score = 0
    location = str(profile.get("location", "")).lower()
    country = str(profile.get("country", "")).lower()
    relocate = signals.get("willing_to_relocate", False)

    in_target = any(loc in location for loc in jd["location_preferences"])
    in_india = "india" in country

    if in_target and in_india:
        loc_score = 10
        reasons.append(f"Located in {profile.get('location', 'target city')}")
    elif in_india and relocate:
        loc_score = 7
        reasons.append(f"In India, willing to relocate from {profile.get('location', 'N/A')}")
    elif relocate:
        loc_score = 4
        reasons.append(f"Willing to relocate from {profile.get('location', 'abroad')}")
    elif in_india:
        loc_score = 3
    else:
        loc_score = 0
        reasons.append(f"Outside India ({profile.get('country', 'N/A')}), not willing to relocate")

    dimensions["location"] = loc_score

    # -----------------------------------------------------------------------
    # COMPOSITE SCORE
    # -----------------------------------------------------------------------
    total = sum(dimensions.values())
    total = max(0, min(total, 100))

    reasoning = "; ".join(reasons)
    return total, reasoning, dimensions


# ===========================================================================
# HARD FILTER — Quick rejection of obviously unfit candidates
# ===========================================================================
def passes_hard_filter(candidate, jd):
    """Return True if candidate should be considered, False to reject."""
    profile = candidate.get("profile", {})
    yoe = profile.get("years_of_experience", 0)

    # Experience bounds (generous)
    if yoe < 3 or yoe > 18:
        return False

    # Hard title rejection — JD explicitly says these are not fits
    curr_title = str(profile.get("current_title", "")).lower()
    if any(rt in curr_title for rt in jd["reject_titles"]):
        # But check career history — maybe they have relevant past roles
        past_titles = " ".join(str(j.get("title", "")).lower() for j in candidate.get("career_history", []))
        if not any(rt in past_titles for rt in jd["relevant_titles"]):
            return False

    return True


# ===========================================================================
# TF-IDF SEMANTIC SCORING — Pure Python implementation
# ===========================================================================
STOP_WORDS = set("""
a an the is are was were be been being have has had do does did will would shall
should can could may might must need to of in for on at by from with as into
through during before after above below between out off over under again further
then once here there when where why how all each every both few more most other
some such no nor not only own same so than too very and but or if while that this
these those am it its he she they them their my your our his her we you i me
""".split())


def tokenize(text):
    return [w for w in re.findall(r'\w+', text.lower()) if w not in STOP_WORDS and len(w) > 2]


def compute_tfidf_similarity(jd_text, candidate_texts):
    """Compute TF-IDF cosine similarity between JD and each candidate."""
    all_texts = [jd_text] + candidate_texts
    N = len(all_texts)

    # Document frequency
    df = Counter()
    tokenized = []
    for text in all_texts:
        tokens = tokenize(text)
        tokenized.append(tokens)
        unique_tokens = set(tokens)
        for t in unique_tokens:
            df[t] += 1

    # IDF
    idf = {w: math.log(N / (1 + count)) for w, count in df.items()}

    # TF-IDF vectors
    def make_tfidf(tokens):
        tf = Counter(tokens)
        vec = {}
        for w, count in tf.items():
            vec[w] = (1 + math.log(count)) * idf.get(w, 0)
        return vec

    jd_vec = make_tfidf(tokenized[0])

    similarities = []
    for i in range(1, len(tokenized)):
        doc_vec = make_tfidf(tokenized[i])
        # Cosine similarity
        common = set(jd_vec.keys()) & set(doc_vec.keys())
        dot = sum(jd_vec[w] * doc_vec[w] for w in common)
        mag1 = math.sqrt(sum(v ** 2 for v in jd_vec.values()))
        mag2 = math.sqrt(sum(v ** 2 for v in doc_vec.values()))
        sim = dot / (mag1 * mag2) if mag1 * mag2 > 0 else 0
        similarities.append(sim)

    return similarities


# ===========================================================================
# JD TEXT — For semantic matching
# ===========================================================================
JD_SEMANTIC_TEXT = """
Senior AI Engineer founding team building intelligence layer for talent platform.
Deep technical depth modern ML systems embeddings retrieval ranking LLMs fine-tuning.
Production experience embeddings-based retrieval systems sentence-transformers BGE E5
deployed real users. Embedding drift index refresh retrieval quality regression production.
Vector databases hybrid search infrastructure Pinecone Weaviate Qdrant Milvus OpenSearch
Elasticsearch FAISS. Strong Python code quality production systems.
Evaluation frameworks ranking systems NDCG MRR MAP offline online correlation A/B testing.
Shipped end-to-end ranking search recommendation system real users meaningful scale.
Product company experience startup engineering scrappy ship fast iterate.
LLM fine-tuning LoRA QLoRA PEFT. Learning to rank XGBoost neural.
Distributed systems large-scale inference optimization.
NLP information retrieval natural language processing text understanding semantic search.
"""


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================
def run_pipeline(candidates_path, output_path):
    jd = JD_CONFIG

    print(f"Reading candidates from: {candidates_path}")
    print("Stage 1: Streaming + Hard Filtering + Honeypot Detection...")

    candidates = []
    total_read = 0
    filtered_out = 0
    honeypots_detected = 0

    with open(candidates_path, 'r', encoding='utf-8') as f:
        for line in f:
            total_read += 1
            if total_read % 25000 == 0:
                print(f"  Processed {total_read} lines... ({len(candidates)} passed filter)")

            if not line.strip():
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Hard filter
            if not passes_hard_filter(c, jd):
                filtered_out += 1
                continue

            # Honeypot detection
            if detect_honeypot(c):
                honeypots_detected += 1
                continue

            candidates.append(c)

    print(f"  Total read: {total_read}")
    print(f"  Hard filtered: {filtered_out}")
    print(f"  Honeypots detected: {honeypots_detected}")
    print(f"  Candidates for scoring: {len(candidates)}")

    # Stage 2: Multi-dimensional scoring
    print("\nStage 2: Multi-dimensional Scoring...")
    scored = []
    for c in candidates:
        score, reasoning, dims = score_candidate(c, jd)
        scored.append({
            "candidate_id": c["candidate_id"],
            "heuristic_score": score,
            "reasoning": reasoning,
            "dims": dims,
            "text": build_candidate_text(c),
        })

    # Take top 2000 by heuristic for semantic re-ranking
    scored.sort(key=lambda x: x["heuristic_score"], reverse=True)
    top_pool = scored[:2000]
    print(f"  Top pool for semantic re-ranking: {len(top_pool)} candidates")

    # Stage 3: TF-IDF semantic re-ranking
    print("\nStage 3: Semantic Re-ranking (TF-IDF)...")
    candidate_texts = [c["text"] for c in top_pool]
    similarities = compute_tfidf_similarity(JD_SEMANTIC_TEXT, candidate_texts)

    for i, c in enumerate(top_pool):
        sem_score = similarities[i] * 100  # Scale to 0-100
        c["semantic_score"] = sem_score
        # Final fusion: 50% heuristic (multi-dimensional), 50% semantic
        c["final_score"] = (c["heuristic_score"] * 0.5) + (sem_score * 0.5)

    # Sort by final score
    top_pool.sort(key=lambda x: x["final_score"], reverse=True)

    # Take top 100
    final_100 = top_pool[:100]

    # Round scores to 4 decimal places and handle tie-breaking
    for c in final_100:
        c["final_score"] = round(c["final_score"], 4)

    # Sort for tie-breaking: descending score, ascending candidate_id
    final_100.sort(key=lambda x: (-x["final_score"], x["candidate_id"]))

    # Stage 4: Output
    print(f"\nStage 4: Writing output to {output_path}...")
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, c in enumerate(final_100, 1):
            writer.writerow([
                c["candidate_id"],
                rank,
                f"{c['final_score']:.4f}",
                c["reasoning"]
            ])

    print(f"\nDone! Top 5 candidates:")
    for i, c in enumerate(final_100[:5]):
        print(f"  #{i+1}: {c['candidate_id']} (score: {c['final_score']:.4f})")
        print(f"       {c['reasoning'][:120]}...")

    return output_path


# ===========================================================================
# CLI
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="AI Resume Ranker - Intelligent Candidate Discovery & Ranking"
    )
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to candidates.jsonl file"
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Path to output CSV file"
    )
    args = parser.parse_args()

    output = run_pipeline(args.candidates, args.out)

    # Auto-validate if the validate_submission.py is available
    import os
    validate_script = os.path.join(
        os.path.dirname(args.candidates),
        "validate_submission.py"
    )
    if os.path.exists(validate_script):
        print(f"\nAuto-validating with {validate_script}...")
        import subprocess
        result = subprocess.run(
            [sys.executable, validate_script, output],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print(result.stderr)
    else:
        print("\nValidation script not found. Run validate_submission.py manually.")


if __name__ == "__main__":
    main()
