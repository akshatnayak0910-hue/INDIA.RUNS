import streamlit as st
import json
import pandas as pd
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
# pyrefly: ignore [missing-import]
import numpy as np

import re

def clean_text(text):
    """
    Clean text for TF-IDF matching.
    """
    if not text:
        return ""

    text = text.lower()                     # lowercase
    text = re.sub(r"http\S+", "", text)     # remove URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text) # remove punctuation
    text = re.sub(r"\s+", " ", text)        # remove extra spaces

    return text.strip()

# Configure Streamlit page
st.set_page_config(
    page_title="Redrob AI Recruiting Sandbox",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling (dark mode, neon highlights, glassmorphic cards)
st.markdown("""
<style>
    /* Main container styling */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: 'Inter', sans-serif;
    }
    
    /* Title header style */
    .main-title {
        background: linear-gradient(90deg, #a370f7 0%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #8b949e;
        font-size: 1.15rem;
        margin-bottom: 2rem;
    }
    
    /* Premium card design */
    .metric-card {
        background-color: rgba(22, 27, 34, 0.7);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(10px);
        transition: transform 0.2s, border-color 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #58a6ff;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #58a6ff;
        margin-bottom: 0.25rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Candidate profile card */
    .cand-card {
        background: linear-gradient(135deg, rgba(22, 27, 34, 0.9) 0%, rgba(13, 17, 23, 0.9) 100%);
        border: 1px solid #30363d;
        border-left: 5px solid #a370f7;
        border-radius: 8px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    .cand-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #21262d;
        padding-bottom: 0.5rem;
        margin-bottom: 0.75rem;
    }
    
    .cand-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #f0f6fc;
    }
    
    .cand-rank {
        background-color: #238636;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    
    .cand-meta {
        font-size: 0.9rem;
        color: #8b949e;
        margin-bottom: 0.5rem;
    }
    
    .cand-reason {
        background-color: rgba(56, 189, 248, 0.08);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 4px;
        padding: 0.75rem;
        font-size: 0.95rem;
        color: #e6edf3;
        line-height: 1.4;
    }
    
    /* Status indicators */
    .badge-pill {
        display: inline-block;
        padding: 0.15rem 0.5rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 500;
        margin-right: 0.5rem;
    }
    
    .badge-green { background-color: rgba(35, 134, 54, 0.2); color: #56d364; border: 1px solid rgba(35, 134, 54, 0.4); }
    .badge-blue { background-color: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }
</style>
""", unsafe_allow_html=True)

# Main Title and Description
st.markdown("<h1 class='main-title'>🧠 Redrob Candidate Discovery Sandbox</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>A working hosted environment to run, test, and audit our AI-driven predictive ranking engine offline.</p>", unsafe_allow_html=True)

# ----------------- PIPELINE LOGIC -----------------
CONSULTING_COMPANIES = ["tcs", "tata consultancy services", "infosys", "wipro", "accenture", "cognizant", "capgemini", "hcl", "tech mahindra", "mindtree", "l&t info", "lnt info", "l&t technology", "lnt technology", "mphasis", "coforge", "hexaware", "persistent systems", "ust global", "virtusa", "deloitte", "pwc", "ey", "kpmg", "zensar", "cyient", "ltimindtree", "dxc", "ibm"]
UNRELATED_TITLES = ["marketing manager", "sales executive", "content writer", "hr manager", "accountant", "graphic designer", "customer support", "civil engineer", "mechanical engineer", "sales manager", "recruiter", "talent acquisition", "product marketer", "seo specialist", "copywriter", "business development", "finance analyst", "operations associate", "office administrator"]
JD_QUERY = "Senior AI Engineer Founding Team embeddings-based retrieval systems sentence-transformers OpenAI embeddings BGE E5 vector databases Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS python evaluation frameworks ranking systems NDCG MRR MAP A/B testing LLM fine-tuning LoRA QLoRA PEFT learning-to-rank XGBoost neural LTR distributed systems large-scale inference optimization MLOps"

def is_honeypot(cand):
    profile = cand.get("profile", {})
    career = cand.get("career_history", [])
    skills = cand.get("skills", [])
    education = cand.get("education", [])
    
    # Rule 1: Single job duration exceeds total experience
    years_exp = profile.get("years_of_experience", 0)
    max_months = years_exp * 12
    for job in career:
        if job.get("duration_months", 0) > max_months + 6:
            return True
            
    # Rule 2: Job duration exceeds elapsed time
    ref_date = datetime.strptime("2026-06-27", "%Y-%m-%d")
    for job in career:
        start = job.get("start_date")
        end = job.get("end_date")
        dur = job.get("duration_months", 0)
        if start:
            try:
                start_dt = datetime.strptime(start, "%Y-%m-%d")
                end_dt = datetime.strptime(end, "%Y-%m-%d") if end else ref_date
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
                if yr < earliest_job_yr: earliest_job_yr = yr
            except: pass
    if earliest_job_yr != 9999:
        if years_exp > (2026 - earliest_job_yr) + 2:
            return True
            
    # Rule 4: Education start_year > end_year
    for edu in education:
        if edu.get("start_year", 0) > edu.get("end_year", 0):
            return True
            
    # Rule 5: 5 or more Expert/Advanced skills with 0 duration
    expert_zero_count = sum(1 for s in skills if s.get("proficiency") in ["expert", "advanced"] and s.get("duration_months", 0) == 0)
    if expert_zero_count >= 5:
        return True
        
    return False

def is_consulting_only(career):
    if not career: return False
    return all(any(cc in job.get("company", "").lower() for cc in CONSULTING_COMPANIES) for job in career)

def generate_reasoning(cand, exp, loc, title, matched_skills):
    signals = cand.get("redrob_signals", {})
    notice_days = signals.get("notice_period_days", 90)
    willing_reloc = signals.get("willing_to_relocate", False)
    
    reasons = []
    if 5 <= exp <= 9:
        reasons.append(f"Highly qualified {title} with {exp} years of experience matching the 5-9 years sweet spot.")
    else:
        reasons.append(f"{title} with {exp} years of experience.")
        
    loc_clean = loc.split(",")[0].strip()
    if "pune" in loc.lower() or "noida" in loc.lower():
        reasons.append(f"Already based in {loc_clean}, aligning with the hybrid model.")
    elif willing_reloc:
        reasons.append(f"Currently in {loc_clean} but willing to relocate.")
    else:
        reasons.append(f"Located in {loc_clean}.")
        
    if matched_skills:
        reasons.append(f"Demonstrates strong knowledge in {', '.join(matched_skills[:2])}.")
    if notice_days <= 30:
        reasons.append("Available immediately.")
        
    return " ".join(reasons[:2])

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("### ⚙️ Ranker Configuration")
    st.info("The ranker uses a hybrid scoring pipeline matching candidates against the **Senior AI Engineer — Founding Team** Job Description.")
    
    st.markdown("#### Weighting Parameters")
    w_text = st.slider("Text Similarity Weight", 0.0, 1.0, 0.50, 0.05)
    w_exp = st.slider("Experience Weight", 0.0, 1.0, 0.25, 0.05)
    w_loc = st.slider("Location Weight", 0.0, 1.0, 0.15, 0.05)
    w_edu = st.slider("Education Weight", 0.0, 1.0, 0.10, 0.05)
    
    # Normalize weights automatically
    total_w = w_text + w_exp + w_loc + w_edu
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"Weights sum to {total_w:.2f}. They will be normalized during ranking.")

# ----------------- FILE UPLOAD -----------------
uploaded_file = st.file_uploader("Upload candidate file (.jsonl or .json)", type=["jsonl", "json"])

if uploaded_file is not None:
    # Read candidates
    candidates = []
    file_contents = uploaded_file.read().decode("utf-8")
    
    if uploaded_file.name.endswith(".json"):
        try:
            candidates = json.loads(file_contents)
        except Exception as e:
            st.error(f"Error parsing JSON: {e}")
    else:
        # JSONL format
        for line in file_contents.splitlines():
            if line.strip():
                try:
                    candidates.append(json.loads(line))
                except:
                    pass
                    
    total_loaded = len(candidates)
    
    if total_loaded == 0:
        st.warning("No valid candidate profiles loaded.")
    else:
        # Run Ranking Pipeline
        honeypot_count = 0
        consulting_count = 0
        unrelated_count = 0
        outside_india_count = 0
        
        valid_cands = []
        filler_cands = []
        
        for cand in candidates:
            # Check 1: Honeypot
            if is_honeypot(cand):
                honeypot_count += 1
                continue
                
            profile = cand.get("profile", {})
            career = cand.get("career_history", [])
            
            # Check other filters sequentially
            if is_consulting_only(career):
                consulting_count += 1
                filler_cands.append(cand)
                continue
                
            curr_title = profile.get("current_title", "").lower()
            if any(ut in curr_title for ut in UNRELATED_TITLES):
                unrelated_count += 1
                filler_cands.append(cand)
                continue
                
            country = profile.get("country", "").lower()
            if country != "india":
                outside_india_count += 1
                filler_cands.append(cand)
                continue
                
            valid_cands.append(cand)
            
        shortlist_candidates = []
        
        # Combine pools (qualified first, then fillers)
        candidates_to_process = [(cand, False) for cand in valid_cands] + [(cand, True) for cand in filler_cands]
        
        if len(candidates_to_process) > 0:
            # TF-IDF Matching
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
            
            ref_date = datetime.strptime("2026-06-27", "%Y-%m-%d")
            
            # Normalize weights
            n_w_text = w_text / total_w
            n_w_exp = w_exp / total_w
            n_w_loc = w_loc / total_w
            n_w_edu = w_edu / total_w
            
            for idx, (cand, is_filler) in enumerate(candidates_to_process):
                profile = cand.get("profile", {})
                signals = cand.get("redrob_signals", {})
                
                # 1. Experience score
                years_exp = profile.get("years_of_experience", 0)
                exp_score = 0.05
                if 5 <= years_exp <= 9: exp_score = 1.0
                elif 4 <= years_exp < 5 or 9 < years_exp <= 11: exp_score = 0.8
                elif 3 <= years_exp < 4 or 11 < years_exp <= 13: exp_score = 0.5
                elif 2 <= years_exp < 3: exp_score = 0.2
                
                # 2. Location score
                loc = profile.get("location", "").lower()
                country = profile.get("country", "").lower()
                willing_reloc = signals.get("willing_to_relocate", False)
                
                loc_score = 0.0
                if "pune" in loc or "noida" in loc: loc_score = 1.0
                elif any(c in loc for c in ["delhi", "gurgaon", "ncr", "ghaziabad", "faridabad"]): loc_score = 0.9
                elif any(c in loc for c in ["hyderabad", "mumbai", "bangalore", "bengaluru", "chennai", "kolkata", "ahmedabad"]):
                    loc_score = 0.8 if willing_reloc else 0.4
                else:
                    loc_score = 0.5 if (country == "india" and willing_reloc) else (0.2 if country == "india" else 0.0)
                    
                # 3. Education score
                edu_score = 0.3
                for edu in cand.get("education", []):
                    tier = edu.get("tier", "unknown")
                    if tier == "tier_1": edu_score = max(edu_score, 1.0)
                    elif tier == "tier_2": edu_score = max(edu_score, 0.8)
                    elif tier == "tier_3": edu_score = max(edu_score, 0.6)
                    
                # 4. Behavioral Multipliers
                open_factor = 1.2 if signals.get("open_to_work_flag", False) else 1.0
                
                last_active = signals.get("last_active_date", "")
                active_factor = 0.1
                if last_active:
                    try:
                        la_dt = datetime.strptime(last_active, "%Y-%m-%d")
                        days_inactive = (ref_date - la_dt).days
                        active_factor = 1.2 if days_inactive <= 30 else (1.0 if days_inactive <= 90 else (0.8 if days_inactive <= 180 else 0.2))
                    except: pass
                    
                resp_rate = signals.get("recruiter_response_rate", 0.0)
                resp_factor = 1.2 if resp_rate > 0.8 else (1.0 if resp_rate > 0.5 else (0.7 if resp_rate > 0.2 else 0.2))
                
                notice_days = signals.get("notice_period_days", 90)
                notice_factor = 1.2 if notice_days <= 30 else (1.0 if notice_days <= 60 else (0.8 if notice_days <= 90 else 0.4))
                
                # Bonus
                bonus = 1.0
                if signals.get("connection_count", 0) > 500: bonus += 0.02
                if signals.get("endorsements_received", 0) > 50: bonus += 0.03
                if signals.get("profile_completeness_score", 0) > 80: bonus += 0.05
                
                behavior_mult = open_factor * active_factor * resp_factor * notice_factor * bonus
                
                # Compound score
                text_sim = similarities[idx]
                struct_score = (n_w_text * text_sim) + (n_w_exp * exp_score) + (n_w_loc * loc_score) + (n_w_edu * edu_score)
                final_score = struct_score * behavior_mult
                
                # Matched skills
                cand_skills = [s.get("name", "") for s in cand.get("skills", [])]
                matched_skills = [s for s in cand_skills if s.lower() in JD_QUERY.lower()]
                
                if is_filler:
                    # Shift score below all qualified candidates
                    final_score *= 0.001
                    reasoning = "Adjacent skills only - likely below cutoff but included as final filler given experience and engagement signals."
                else:
                    reasoning = generate_reasoning(
                        cand=cand,
                        exp=years_exp,
                        loc=profile.get("location", "India"),
                        title=profile.get("current_title", "Software Engineer"),
                        matched_skills=matched_skills
                    )
                
                shortlist_candidates.append({
                    "candidate_id": cand.get("candidate_id"),
                    "score": final_score,
                    "exp": years_exp,
                    "location": profile.get("location", "India"),
                    "title": profile.get("current_title", "Software Engineer"),
                    "reasoning": reasoning
                })
                
            # Sort: Primary by rounded score descending, Secondary by ID ascending
            shortlist_candidates.sort(key=lambda x: (-round(x["score"], 4), x["candidate_id"]))
            
        # ----------------- DISPLAY METRICS -----------------
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{total_loaded}</div>
                <div class='metric-label'>Total Uploaded</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card' style='border-left: 4px solid #f87171;'>
                <div class='metric-value' style='color: #f87171;'>{honeypot_count}</div>
                <div class='metric-label'>Honeypots Caught</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card' style='border-left: 4px solid #fbbf24;'>
                <div class='metric-value' style='color: #fbbf24;'>{consulting_count + unrelated_count + outside_india_count}</div>
                <div class='metric-label'>Excluded / Traps</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class='metric-card' style='border-left: 4px solid #34d399;'>
                <div class='metric-value' style='color: #34d399;'>{len(shortlist_candidates)}</div>
                <div class='metric-label'>Qualified Pool</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # ----------------- EXPORT CSV -----------------
        top_100 = shortlist_candidates[:100]
        
        # Prepare export dataframe
        export_df = pd.DataFrame(top_100)
        export_df["rank"] = range(1, len(top_100) + 1)
        export_df = export_df[["candidate_id", "rank", "score", "reasoning"]]
        export_df["score"] = export_df["score"].round(4)
        
        csv_data = export_df.to_csv(index=False).encode('utf-8')
        
        st.download_button(
            label="📥 Download Validated Ranked CSV",
            data=csv_data,
            file_name="sandbox_ranked_shortlist.csv",
            mime="text/csv"
        )
        
        st.markdown("### 🏆 Top 15 Best-Fit Candidates Shortlist")
        
        # Display top candidates as beautiful visual cards
        for rank, cand in enumerate(top_100[:15], 1):
            st.markdown(f"""
            <div class='cand-card'>
                <div class='cand-header'>
                    <div class='cand-title'>👤 {cand['candidate_id']} — {cand['title']}</div>
                    <div class='cand-rank'>Rank {rank}</div>
                </div>
                <div class='cand-meta'>
                    <span class='badge-pill badge-green'>Score: {cand['score']:.4f}</span>
                    <span class='badge-pill badge-blue'>Experience: {cand['exp']} years</span>
                    <span>📍 Location: {cand['location']}</span>
                </div>
                <div class='cand-reason'>
                    <strong>AI Recruiter Reasoning:</strong> {cand['reasoning']}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        # Data inspection table
        with st.expander("🔍 View Full Top 100 Ranked Candidate Table"):
            st.dataframe(export_df, use_container_width=True)
            
else:
    st.info("💡 Please upload a candidate JSONL or JSON file to run the predictive ranking sandbox.")
    
    st.markdown("### 📂 Quick Sample Test")
    st.markdown("""
    You can test the system locally using:
    1. The first 50 candidates sample: `sample_candidates.json`
    2. The full 100,000 candidate dataset: `candidates.jsonl`
    """)
