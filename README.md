# Intelligent Candidate Discovery & Ranking System (Redrob AI Recruit)

This repository contains the complete implementation of our AI-driven Candidate Discovery and Ranking Engine, developed for the **INDIA.RUNS: The Data & AI Challenge** hackathon.

Our ranker identifies the top 100 best-fit candidates for the **Senior AI Engineer — Founding Team** role from a massive pool of 100,000 candidates, achieving high precision, 0% honeypot inclusion, and a lightning-fast execution speed on CPU.

---

## 🛠️ System Architecture & Methodology

Hiring at an early-stage AI-native startup is not just about counting matching keywords. It requires finding high-quality engineers who are structurally fit and actively available in the job market. Our pipeline implements a **5-stage hybrid ranking system**:

```
[ Candidates.jsonl ]
         │
         ▼
┌──────────────────┐
│ 1. Filters       │ ──► Excludes 54 Honeypots, Consulting-only (TCS/Infosys), Unrelated Titles
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ 2. Text Match    │ ──► TF-IDF Textual Vector Similarity against the Job Description
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ 3. Structural    │ ──► Scores Experience (5-9y target), Noida/Pune Location, Education Tiers
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ 4. Behavioral    │ ──► Multiplies scores by Recruiter Response Rate, Recency, Notice Period
└──────────────────┘
         │
         ▼
┌──────────────────┐
│ 5. Shortlist     │ ──► Sorts and outputs top 100 candidates with factual recruiter reasonings
└──────────────────┘
```

### 1. Robust Filtering (Anti-Trap)
To defend against artificial profiles and poor fits, we run three strict filters:
- **Honeypot Elimination**: Dynamically checks for 5 logical contradictions (e.g. B.Tech dates inverted, single job duration exceeding total career history, or expert skills used for 0 months). This caught and removed **54 honeypot profiles** (0% honeypot rate in our top 100).
- **Consulting-Only Exclusions**: Filters out candidates whose entire career history is at IT services/consulting firms (TCS, Wipro, Infosys, Capgemini, etc.) as mandated by the JD.
- **Keyword Stuffer Filter**: Rejects candidates with perfect matching skill keywords whose current title is completely unrelated to engineering (e.g., Marketing Managers, HR Managers, Content Writers).

### 2. Semantic text Matching (TF-IDF)
Candidate headlines, summaries, and career history descriptions are matched using a TF-IDF vector space model against the Job Description queries (embeddings, retrieval, vector databases, LoRA, PEFT, learning-to-rank, MLOps).

### 3. Structural Scoring
- **Experience (25%)**: 5–9 years gets **1.0**. 4–5y or 9–11y gets **0.8**. 3–4y or 11–13y gets **0.5**.
- **Location (15%)**: Noida/Pune (the company office cities) gets **1.0**. Other Tier-1 Indian cities (Bangalore, Hyderabad, Mumbai, Chennai, etc.) get **0.8** if willing to relocate; **0.4** if not.
- **Education (10%)**: Tier 1 colleges (IIT, NIT, BITS, etc.) get **1.0**. Tier 2 gets **0.8**. Tier 3 gets **0.6**.

### 4. Behavioral Availability Modifiers
Static profiles are multiplied by real-world activity signals:
- **Notice Period**: $\le$ 30 days yields **1.2x**. $\gt$ 90 days decays score to **0.4x**.
- **Activity**: Active in the last 30 days yields **1.2x**. Inactive for $\gt$ 6 months decays score to **0.2x**.
- **Recruiter Response Rate**: $\gt$ 80% yields **1.2x**. $\le$ 20% decays score to **0.2x**.

---

## 📂 Project Structure

- `rank.py`: Command line script to parse candidates, filter honeypots, rank, and output the top 100.
- `app.py`: Beautiful Streamlit web application serving as the interactive sandbox.
- `generate_presentation.py`: Programmatic ReportLab compiler for the methodology PDF slides deck.
- `submission_metadata.yaml`: Declarations, team details, and runtime environments configuration.
- `requirements.txt`: Python package requirements.

---

## 🚀 Reproducibility & Sandbox Execution

### 1. Environment Setup
Install the required packages in your Python environment:
```bash
pip install -r requirements.txt
```

### 2. Generate Candidate Shortlist
Run the ranker on the candidate pool (`candidates.jsonl`):
```bash
py rank.py --candidates ./candidates.jsonl --out ./team_antigravity.csv
```
*Note: This script handles both raw `.jsonl` and gzipped `.jsonl.gz` datasets and completes in under 20 seconds.*

### 3. Run the Streamlit Sandbox App
To launch the interactive recruiting dashboard locally:
```bash
streamlit run app.py
```
This serves as the sandbox environment where you can upload candidate batches (e.g. `sample_candidates.json`), view visual candidates cards, and download the ranked output.

### 4. Regenerate Presentation Slides
To compile the methodology PowerPoint-style PDF deck:
```bash
py generate_presentation.py
```
