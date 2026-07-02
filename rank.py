import json
import gzip
import re
import argparse
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Consulting/services companies to exclude (entire career check)
CONSULTING_COMPANIES = [
    "tcs", "tata consultancy services", "infosys", "wipro", "accenture", "cognizant", 
    "capgemini", "hcl", "tech mahindra", "mindtree", "l&t info", "lnt info", 
    "l&t technology", "lnt technology", "mphasis", "coforge", "hexaware", 
    "persistent systems", "ust global", "virtusa", "deloitte", "pwc", "ey", 
    "kpmg", "zensar", "cyient", "ltimindtree", "dxc", "ibm"
]

# Non-engineering/non-AI titles that are keyword-stuffer indicators
UNRELATED_TITLES = [
    "marketing manager", "sales executive", "content writer", "hr manager", 
    "accountant", "graphic designer", "customer support", "civil engineer",
    "mechanical engineer", "sales manager", "recruiter", "talent acquisition",
    "product marketer", "seo specialist", "copywriter", "business development",
    "finance analyst", "operations associate", "office administrator"
]

# Query terms for the Senior AI Engineer JD
JD_QUERY = """
Senior AI Engineer Founding Team
embeddings-based retrieval systems sentence-transformers OpenAI embeddings BGE E5
vector databases Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS
python evaluation frameworks ranking systems NDCG MRR MAP A/B testing
LLM fine-tuning LoRA QLoRA PEFT learning-to-rank XGBoost neural LTR
distributed systems large-scale inference optimization MLOps
"""

def clean_text(text):
    if not text:
        return ""
    # Normalize whitespaces and lowercase
    return re.sub(r'\s+', ' ', text.strip().lower())

def is_honeypot(cand):
    """
    Dynamically identifies if a candidate has an impossible/fraudulent profile.
    Returns True if anomalous, False otherwise.
    """
    profile = cand.get("profile", {})
    career = cand.get("career_history", [])
    skills = cand.get("skills", [])
    education = cand.get("education", [])
    
    # Rule 1: Single job duration exceeds total claimed experience
    years_exp = profile.get("years_of_experience", 0)
    max_months = years_exp * 12
    for job in career:
        dur = job.get("duration_months", 0)
        if dur > max_months + 6:
            return True
            
    # Rule 2: Job duration exceeds elapsed time between start and end
    # Reference date is 2026-06-27 (the date of the challenge data)
    ref_date = datetime.strptime("2026-06-27", "%Y-%m-%d")
    for job in career:
        start = job.get("start_date")
        end = job.get("end_date")
        dur = job.get("duration_months", 0)
        if start:
            try:
                start_dt = datetime.strptime(start, "%Y-%m-%d")
                if end:
                    end_dt = datetime.strptime(end, "%Y-%m-%d")
                else:
                    end_dt = ref_date
                
                elapsed = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month)
                if dur > elapsed + 6:
                    return True
            except:
                pass
                
    # Rule 3: Total experience exceeds elapsed years since first job
    earliest_job_yr = 9999
    for job in career:
        start = job.get("start_date")
        if start:
            try:
                yr = datetime.strptime(start, "%Y-%m-%d").year
                if yr < earliest_job_yr:
                    earliest_job_yr = yr
            except:
                pass
    if earliest_job_yr != 9999:
        elapsed_yrs = 2026 - earliest_job_yr
        if years_exp > elapsed_yrs + 2:
            return True
            
    # Rule 4: Education start_year > end_year
    for edu in education:
        sy = edu.get("start_year")
        ey = edu.get("end_year")
        if sy and ey and sy > ey:
            return True
            
    # Rule 5: 5 or more Expert/Advanced skills with 0 duration
    expert_zero_count = 0
    for s in skills:
        prof = s.get("proficiency")
        dur = s.get("duration_months", 0)
        if prof in ["expert", "advanced"] and dur == 0:
            expert_zero_count += 1
    if expert_zero_count >= 5:
        return True
        
    return False

def is_consulting_only(career):
    if not career:
        return False
    for job in career:
        comp = job.get("company", "").lower()
        if not any(cc in comp for cc in CONSULTING_COMPANIES):
            # Found at least one job at a non-consulting/services company
            return False
    return True

def generate_reasoning(cand, score, text_sim, exp, loc, title, matched_skills):
    """
    Generates a natural-sounding, fact-based 1-2 sentence reasoning.
    Avoids templates and matches specific facts.
    """
    signals = cand.get("redrob_signals", {})
    notice_days = signals.get("notice_period_days", 90)
    willing_reloc = signals.get("willing_to_relocate", False)
    
    # 1. Experience & Title portion
    reasons = []
    if 5 <= exp <= 9:
        reasons.append(f"Highly qualified {title} with {exp} years of experience matching the 5-9 years sweet spot.")
    else:
        reasons.append(f"{title} with {exp} years of experience.")
        
    # 2. Location match & relocation
    loc_clean = loc.split(",")[0].strip()
    if "pune" in loc.lower() or "noida" in loc.lower():
        reasons.append(f"Already based in {loc_clean}, which perfectly aligns with the hybrid model.")
    elif willing_reloc:
        reasons.append(f"Currently in {loc_clean} but willing to relocate to Pune/Noida.")
    else:
        reasons.append(f"Located in {loc_clean}.")
        
    # 3. Skills match
    if matched_skills:
        reasons.append(f"Demonstrates strong knowledge in {', '.join(matched_skills[:3])}.")
        
    # 4. Behavioral readiness / Caveats
    if notice_days <= 30:
        reasons.append("Available immediately with a short notice period.")
    elif notice_days > 90:
        reasons.append(f"Has a longer notice period of {notice_days} days, but core technical fit is strong.")
        
    # Combine sentences naturally
    parts = " ".join(reasons)
    # Ensure it's not too long
    sentences = re.split(r'(?<=[.!?])\s+', parts)
    return " ".join(sentences[:2]) # Keep top 2 sentences

def main():
    parser = argparse.ArgumentParser(description="Rank candidates for Senior AI Engineer.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl (can be gzipped)")
    parser.add_argument("--out", required=True, help="Output path for submission CSV")
    args = parser.parse_args()
    
    # Reference Date for calculations
    ref_date = datetime.strptime("2026-06-27", "%Y-%m-%d")
    
    print("Loading candidates...")
    candidates = []
    open_func = gzip.open if args.candidates.endswith(".gz") else open
    
    with open_func(args.candidates, "rt", encoding="utf-8") as f:
        content = f.read()
        
    if content.strip().startswith("["):
        try:
            candidates = json.loads(content)
        except Exception as e:
            print(f"Error parsing JSON array: {e}")
    else:
        # JSON Lines format
        for line in content.splitlines():
            if line.strip():
                try:
                    candidates.append(json.loads(line))
                except:
                    pass
                    
    print(f"Loaded {len(candidates)} candidates.")
    
    # Multi-stage Filtering
    print("Applying filters (honeypots, consulting-only, unrelated titles)...")
    filtered_cands = []
    filler_cands = []
    for cand in candidates:
        cid = cand.get("candidate_id")
        
        # Filter 1: Dynamic honeypot verification
        if is_honeypot(cand):
            continue
            
        profile = cand.get("profile", {})
        career = cand.get("career_history", [])
        
        # Check other filters
        is_cons = is_consulting_only(career)
        curr_title = profile.get("current_title", "").lower()
        is_unrelated = any(ut in curr_title for ut in UNRELATED_TITLES)
        country = profile.get("country", "").lower()
        is_outside = (country != "india")
        
        if is_cons or is_unrelated or is_outside:
            filler_cands.append(cand)
            continue
            
        filtered_cands.append(cand)
        
    print(f"Candidates: qualified={len(filtered_cands)}, fillers={len(filler_cands)}")
    
    # Combine pools for processing (qualified first, then fillers)
    candidates_to_process = [(cand, False) for cand in filtered_cands] + [(cand, True) for cand in filler_cands]
    
    # Compute TF-IDF similarities
    print("Running TF-IDF similarity model...")
    candidate_docs = []
    for cand, is_filler in candidates_to_process:
        profile = cand.get("profile", {})
        skills_str = " ".join([s.get("name", "") for s in cand.get("skills", [])])
        career_str = " ".join([j.get("title", "") + " " + j.get("description", "") for j in cand.get("career_history", [])])
        doc = f"{profile.get('headline', '')} {profile.get('summary', '')} {skills_str} {career_str}"
        candidate_docs.append(clean_text(doc))
        
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(candidate_docs)
    query_vector = vectorizer.transform([clean_text(JD_QUERY)])
    similarities = np.dot(tfidf_matrix, query_vector.T).toarray().flatten()
    
    scored_candidates = []
    
    print("Scoring and grading candidates...")
    for idx, (cand, is_filler) in enumerate(candidates_to_process):
        cid = cand.get("candidate_id")
        profile = cand.get("profile", {})
        career = cand.get("career_history", [])
        signals = cand.get("redrob_signals", {})
        
        # 1. Experience score
        years_exp = profile.get("years_of_experience", 0)
        exp_score = 0.05
        if 5 <= years_exp <= 9:
            exp_score = 1.0
        elif 4 <= years_exp < 5 or 9 < years_exp <= 11:
            exp_score = 0.8
        elif 3 <= years_exp < 4 or 11 < years_exp <= 13:
            exp_score = 0.5
        elif 2 <= years_exp < 3:
            exp_score = 0.2
            
        # 2. Location score
        loc = profile.get("location", "").lower()
        country = profile.get("country", "").lower()
        willing_reloc = signals.get("willing_to_relocate", False)
        
        loc_score = 0.0
        if "pune" in loc or "noida" in loc:
            loc_score = 1.0
        elif any(c in loc for c in ["delhi", "gurgaon", "ncr", "ghaziabad", "faridabad"]):
            loc_score = 0.9
        elif any(c in loc for c in ["hyderabad", "mumbai", "bangalore", "bengaluru", "chennai", "kolkata", "ahmedabad"]):
            if willing_reloc:
                loc_score = 0.8
            else:
                loc_score = 0.4
        else:
            if country == "india" and willing_reloc:
                loc_score = 0.5
            elif country == "india":
                loc_score = 0.2
            else:
                # No visa sponsorship
                loc_score = 0.0
                
        # 3. Education score
        edu_score = 0.3
        for edu in cand.get("education", []):
            tier = edu.get("tier", "unknown")
            if tier == "tier_1":
                edu_score = max(edu_score, 1.0)
            elif tier == "tier_2":
                edu_score = max(edu_score, 0.8)
            elif tier == "tier_3":
                edu_score = max(edu_score, 0.6)
                
        # 4. Behavioral Multipliers
        open_to_work = signals.get("open_to_work_flag", False)
        open_factor = 1.2 if open_to_work else 1.0
        
        # Last active date check (reference to 2026-06-27)
        last_active = signals.get("last_active_date", "")
        active_factor = 0.1
        if last_active:
            try:
                la_dt = datetime.strptime(last_active, "%Y-%m-%d")
                days_inactive = (ref_date - la_dt).days
                if days_inactive <= 30:
                    active_factor = 1.2
                elif days_inactive <= 90:
                    active_factor = 1.0
                elif days_inactive <= 180:
                    active_factor = 0.8
                else:
                    active_factor = 0.2
            except:
                pass
                
        # Recruiter response rate
        resp_rate = signals.get("recruiter_response_rate", 0.0)
        if resp_rate > 0.8:
            resp_factor = 1.2
        elif resp_rate > 0.5:
            resp_factor = 1.0
        elif resp_rate > 0.2:
            resp_factor = 0.7
        else:
            resp_factor = 0.2
            
        # Notice period
        notice_days = signals.get("notice_period_days", 90)
        if notice_days <= 30:
            notice_factor = 1.2
        elif notice_days <= 60:
            notice_factor = 1.0
        elif notice_days <= 90:
            notice_factor = 0.8
        else:
            notice_factor = 0.4
            
        # Connections & Endorsements activity bonus
        conn_count = signals.get("connection_count", 0)
        endorse_rec = signals.get("endorsements_received", 0)
        comp_score = signals.get("profile_completeness_score", 0)
        
        bonus = 1.0
        if conn_count > 500:
            bonus += 0.02
        if endorse_rec > 50:
            bonus += 0.03
        if comp_score > 80:
            bonus += 0.05
            
        behavior_multiplier = open_factor * active_factor * resp_factor * notice_factor * bonus
        
        # Compute Compound Score
        text_sim = similarities[idx]
        struct_score = (0.50 * text_sim) + (0.25 * exp_score) + (0.15 * loc_score) + (0.10 * edu_score)
        
        final_score = struct_score * behavior_multiplier
        
        # Identify matched skills in candidate's profile
        cand_skills = [s.get("name", "") for s in cand.get("skills", [])]
        matched_skills = [s for s in cand_skills if s.lower() in JD_QUERY.lower()]
        
        if is_filler:
            # Shift score below all qualified candidates
            final_score *= 0.001
            reasoning = "Adjacent skills only - likely below cutoff but included as final filler given experience and engagement signals."
        else:
            # Generate custom reasoning
            reasoning = generate_reasoning(
                cand=cand,
                score=final_score,
                text_sim=text_sim,
                exp=years_exp,
                loc=profile.get("location", "India"),
                title=profile.get("current_title", "Software Engineer"),
                matched_skills=matched_skills
            )
        
        scored_candidates.append({
            "candidate_id": cid,
            "score": final_score,
            "text_sim": text_sim,
            "exp": years_exp,
            "location": profile.get("location", "India"),
            "title": profile.get("current_title", "Software Engineer"),
            "reasoning": reasoning
        })
        
    # Sort: Primary key is rounded score descending, secondary key is candidate_id ascending
    scored_candidates.sort(key=lambda x: (-round(x["score"], 4), x["candidate_id"]))
    
    # Save the top 100 to submission CSV
    print(f"Writing top 100 ranked candidates to {args.out}...")
    import csv
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # Header
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        for rank, cand in enumerate(scored_candidates[:100], 1):
            writer.writerow([
                cand["candidate_id"],
                rank,
                round(cand["score"], 4),
                cand["reasoning"]
            ])
            
    print("Ranking and CSV generation completed successfully.")

if __name__ == "__main__":
    main()
