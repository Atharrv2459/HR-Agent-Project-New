"""
HR Recruitment Agent — Streamlit GUI
══════════════════════════════════════
Pages:
  1. 🏠 Home          — Fill job details, generate JD with LangGraph + HuggingFace
  2. 📋 Review (HITL) — HR reads JD, approves / edits / rejects
  3. 🌐 Job Board      — Mock job platform showing the live posting (opens on approve)
  4. 📊 Dashboard      — History of all posted JDs in session

ATS posting functions from the original code are kept but commented out.
On approval, instead of calling Greenhouse / Lever / Workable, we open the
mock job board page inside Streamlit using session state navigation.
"""

import os
import time
import streamlit as st
from dotenv import load_dotenv
import smtplib
from email.mime.text import MIMEText

load_dotenv()

# ── Optional LangGraph imports (graceful fallback if HF token not set) ────────
try:
    from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    from langchain_core.messages import HumanMessage, AIMessage
    from typing import Annotated, Literal
    from typing_extensions import TypedDict
    from langgraph.graph.message import add_messages
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TalentFlow — HR Recruitment Agent",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STYLES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base tokens ── */
:root {
  --brand:       #2563EB;
  --brand-light: #EFF6FF;
  --brand-dark:  #1E40AF;
  --accent:      #10B981;
  --warn:        #F59E0B;
  --danger:      #EF4444;
  --surface:     #F8FAFC;
  --border:      #E2E8F0;
  --text:        #0F172A;
  --muted:       #64748B;
  --radius:      10px;
}

/* ── App shell ── */
.stApp { background: var(--surface); }
[data-testid="stSidebar"] {
  background: #0F172A !important;
  border-right: 1px solid #1E293B;
}
[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
[data-testid="stSidebar"] .sidebar-brand { color: #fff !important; }

/* ── Section cards ── */
.card {
  background: #fff;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.5rem 2rem;
  margin-bottom: 1.25rem;
  box-shadow: 0 1px 3px rgba(0,0,0,.06);
}

/* ── Page header ── */
.page-header {
  background: linear-gradient(135deg, #1E40AF 0%, #2563EB 60%, #3B82F6 100%);
  border-radius: var(--radius);
  padding: 2rem 2.5rem;
  margin-bottom: 1.75rem;
  color: #fff;
}
.page-header h1 { margin: 0; font-size: 1.75rem; font-weight: 700; }
.page-header p  { margin: .35rem 0 0; opacity: .85; font-size: .95rem; }

/* ── JD preview box ── */
.jd-box {
  background: #F8FAFC;
  border: 1px solid var(--border);
  border-left: 4px solid var(--brand);
  border-radius: var(--radius);
  padding: 1.4rem 1.75rem;
  white-space: pre-wrap;
  font-family: 'Georgia', serif;
  font-size: .92rem;
  line-height: 1.7;
  max-height: 420px;
  overflow-y: auto;
}

/* ── Status badges ── */
.badge {
  display: inline-block;
  padding: .25rem .7rem;
  border-radius: 999px;
  font-size: .78rem;
  font-weight: 600;
  letter-spacing: .02em;
}
.badge-green  { background: #D1FAE5; color: #065F46; }
.badge-blue   { background: #DBEAFE; color: #1E40AF; }
.badge-yellow { background: #FEF3C7; color: #92400E; }
.badge-red    { background: #FEE2E2; color: #991B1B; }

/* ── Metric tiles ── */
.metric-tile {
  background: #fff;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.25rem 1.5rem;
  text-align: center;
}
.metric-tile .val { font-size: 2rem; font-weight: 700; color: var(--brand); }
.metric-tile .lbl { font-size: .8rem; color: var(--muted); margin-top: .2rem; }

/* ── Mock job board ── */
.job-card-mock {
  background: #fff;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.5rem 2rem;
  margin-bottom: 1rem;
  transition: box-shadow .2s;
}
.job-card-mock:hover { box-shadow: 0 4px 16px rgba(37,99,235,.10); }
.company-logo-placeholder {
  width: 48px; height: 48px;
  background: var(--brand-light);
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.3rem;
  float: left; margin-right: 1rem;
}

/* ── Buttons ── */
.stButton > button {
  border-radius: 8px !important;
  font-weight: 600 !important;
  transition: all .15s !important;
}

/* ── Sidebar nav items ── */
.nav-item {
  padding: .55rem 1rem;
  border-radius: 8px;
  margin: .2rem 0;
  cursor: pointer;
  font-size: .9rem;
  transition: background .15s;
}
.nav-item:hover { background: #1E293B; }
.nav-item.active { background: #2563EB; color: #fff !important; }

/* ── Step indicator ── */
.step-bar {
  display: flex; align-items: center; gap: .5rem;
  margin-bottom: 1.5rem;
}
.step { display: flex; align-items: center; gap: .4rem; font-size: .85rem; }
.step-dot {
  width: 28px; height: 28px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: .75rem; font-weight: 700;
}
.step-dot.done    { background: var(--accent); color: #fff; }
.step-dot.active  { background: var(--brand);  color: #fff; }
.step-dot.waiting { background: var(--border); color: var(--muted); }
.step-line { flex: 1; height: 2px; background: var(--border); }
.step-line.done { background: var(--accent); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "page":           "home",        # home | review | jobboard | dashboard
    "generated_jd":   "",
    "final_jd":       "",
    "job_title":      "",
    "company_name":   "",
    "location":       "",
    "job_type":       "Full-time",
    "experience_level": "Mid-level",
    "key_skills":     [],
    "additional_notes": "",
    "hitl_decision":  "",            # approve | reject | ""
    "posted_jobs":    [],            # list of dicts — history
    "generating":     False,
    "post_time":      "",
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# LANGGRAPH — STATE & GRAPH (used only for JD generation)
# ─────────────────────────────────────────────────────────────────────────────
if LANGGRAPH_AVAILABLE:
    class State(TypedDict):
        messages:          Annotated[list, add_messages]
        job_title:         str
        company_name:      str
        location:          str
        job_type:          str
        experience_level:  str
        key_skills:        list
        additional_notes:  str
        generated_jd:      str
          
        hr_email:          str
        email_status:      str

    def generate_jd_node(state: State) -> State:
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
        if not hf_token:
            # Demo fallback when no token set
            demo_jd = f"""**{state['job_title']}** — {state['company_name']}
📍 {state['location']}  |  {state['job_type']}  |  {state['experience_level']}

**About the Role**
We are looking for a talented {state['job_title']} to join our growing team at {state['company_name']}. You will work on challenging problems and collaborate with a world-class team in a fast-paced environment.

**Key Responsibilities**
• Design and develop high-quality solutions aligned with business objectives
• Collaborate cross-functionally with product, design, and engineering teams
• Mentor junior team members and contribute to best practices
• Own delivery from concept through production
• Participate in code reviews and architecture discussions

**Required Qualifications**
• {state['experience_level']} experience in a relevant role
• Strong proficiency in: {', '.join(state['key_skills']) if state['key_skills'] else 'core technical skills'}
• Excellent communication and problem-solving skills
• Experience working in agile environments

**Nice to Have**
• Experience in a high-growth startup environment
• Contributions to open-source projects
• Domain knowledge relevant to our industry

**What We Offer**
• Competitive compensation and equity package
• Flexible hybrid / remote work model
• Health, dental, and vision insurance
• Annual learning & development budget

Ready to make an impact? Apply at careers@{state['company_name'].lower().replace(' ', '')}.com"""
            state["generated_jd"] = demo_jd
            return state

        endpoint = HuggingFaceEndpoint(
            repo_id="meta-llama/Llama-3.1-8B-Instruct",
            task="text-generation",
            max_new_tokens=1024,
            huggingfacehub_api_token=hf_token,
        )
        llm = ChatHuggingFace(llm=endpoint)

        prompt = f"""<s>[INST] You are an expert HR copywriter. Write a professional job posting.

Job Details:
- Title: {state['job_title']}
- Company: {state['company_name']}
- Location: {state['location']}
- Type: {state['job_type']}
- Experience: {state['experience_level']}
- Skills: {', '.join(state['key_skills'])}
- Notes: {state.get('additional_notes') or 'None'}

Structure your response EXACTLY as:
**[Job Title]** — [Company]
📍 [Location]  |  [Type]  |  [Experience]

**About the Role**
[3-4 sentences]

**Key Responsibilities**
• [6 bullet points]

**Required Qualifications**
• [5 bullet points]

**Nice to Have**
• [3 bullet points]

**What We Offer**
• [4 bullet points]

Output ONLY the posting. No preamble. [/INST]"""

        response = llm.invoke(prompt)
        raw = response.content if hasattr(response, "content") else str(response)
        jd = raw.split("[/INST]")[-1].strip() if "[/INST]" in raw else raw.strip()
        state["generated_jd"] = jd
        return state

    def build_jd_graph():
        g = StateGraph(State)
        g.add_node("generate_jd", generate_jd_node)
        g.set_entry_point("generate_jd")
        g.add_edge("generate_jd", END)
        return g.compile(checkpointer=MemorySaver())


def send_email_node(state: State):

    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))

    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")

    recipient = state["hr_email"]

    subject = f"JD Posted Successfully - {state['job_title']}"

    body = f"""
Hello HR,

Your Job Description has been approved and posted successfully.

Job Title:
{state['job_title']}

Company:
{state['company_name']}

Location:
{state['location']}

Final Job Description:

{state['final_jd']}


Regards,
TalentFlow HR Agent
"""

    try:

        msg = MIMEText(body)

        msg["Subject"] = subject
        msg["From"] = smtp_user
        msg["To"] = recipient

        with smtplib.SMTP(smtp_host, smtp_port) as server:

            server.starttls()

            server.login(
                smtp_user,
                smtp_password
            )

            server.send_message(msg)

        state["email_status"] = "success"

    except Exception as e:

        state["email_status"] = f"failed : {str(e)}"

    return state
# ─────────────────────────────────────────────────────────────────────────────
# COMMENTED OUT — Original ATS posting functions
# Kept for reference; not called anywhere in the Streamlit flow
# ─────────────────────────────────────────────────────────────────────────────

# def _post_greenhouse(state) -> dict:
#     """Greenhouse Harvest API — POST https://harvest.greenhouse.io/v1/jobs"""
#     import base64, requests
#     api_key = os.getenv("GREENHOUSE_API_KEY")
#     board_token = os.getenv("GREENHOUSE_BOARD_TOKEN", "")
#     if not api_key:
#         return {"success": False, "error": "Missing GREENHOUSE_API_KEY"}
#     auth = base64.b64encode(f"{api_key}:".encode()).decode()
#     payload = {
#         "name": state["job_title"],
#         "requisition_id": f"REQ-{int(time.time())}",
#         "notes": state["final_jd"],
#         "offices": [{"name": state["location"]}],
#         "custom_fields": {"employment_type": state["job_type"]},
#     }
#     headers = {"Authorization": f"Basic {auth}", "Content-Type": "application/json", "On-Behalf-Of": "1"}
#     r = requests.post("https://harvest.greenhouse.io/v1/jobs", headers=headers, json=payload, timeout=30)
#     if r.status_code in (200, 201):
#         job_id = r.json().get("id", "unknown")
#         url = f"https://job-boards.greenhouse.io/{board_token}/jobs/{job_id}" if board_token else None
#         return {"success": True, "platform": "greenhouse", "job_id": job_id, "url": url}
#     return {"success": False, "error": f"HTTP {r.status_code}: {r.text[:300]}"}

# def _post_lever(state) -> dict:
#     """Lever Postings API — POST https://api.lever.co/v1/postings"""
#     import base64, requests
#     api_key = os.getenv("LEVER_API_KEY")
#     if not api_key:
#         return {"success": False, "error": "Missing LEVER_API_KEY"}
#     auth = base64.b64encode(f"{api_key}:".encode()).decode()
#     payload = {
#         "text": state["job_title"], "state": "published",
#         "categories": {"location": state["location"], "commitment": state["job_type"]},
#         "descriptionHtml": state["final_jd"].replace("\n", "<br>"),
#     }
#     headers = {"Authorization": f"Basic {auth}", "Content-Type": "application/json"}
#     r = requests.post("https://api.lever.co/v1/postings", headers=headers, json=payload, timeout=30)
#     if r.status_code in (200, 201):
#         data = r.json().get("data", r.json())
#         return {"success": True, "platform": "lever", "job_id": data.get("id"), "url": data.get("hostedUrl")}
#     return {"success": False, "error": f"HTTP {r.status_code}: {r.text[:300]}"}

# def _post_workable(state) -> dict:
#     """Workable API — POST https://{subdomain}.workable.com/spi/v3/jobs"""
#     import requests
#     token = os.getenv("WORKABLE_API_TOKEN")
#     subdomain = os.getenv("WORKABLE_SUBDOMAIN")
#     if not token or not subdomain:
#         return {"success": False, "error": "Missing WORKABLE_API_TOKEN or WORKABLE_SUBDOMAIN"}
#     payload = {
#         "title": state["job_title"], "description": state["final_jd"],
#         "employment_type": state["job_type"].upper().replace("-", "_"),
#         "location": {"city": state["location"]}, "state": "published",
#     }
#     headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
#     r = requests.post(f"https://{subdomain}.workable.com/spi/v3/jobs", headers=headers, json=payload, timeout=30)
#     if r.status_code in (200, 201):
#         shortcode = r.json().get("shortcode", "unknown")
#         return {"success": True, "platform": "workable", "job_id": shortcode,
#                 "url": f"https://apply.workable.com/{subdomain}/j/{shortcode}/"}
#     return {"success": False, "error": f"HTTP {r.status_code}: {r.text[:300]}"}

# def send_confirmation_email_tool(state) -> dict:
#     """SMTP email confirmation after ATS post"""
#     import smtplib
#     from email.mime.text import MIMEText
#     smtp_host = os.getenv("SMTP_HOST"); smtp_port = int(os.getenv("SMTP_PORT", "587"))
#     smtp_user = os.getenv("SMTP_USER"); smtp_pass = os.getenv("SMTP_PASSWORD")
#     to_addr = os.getenv("NOTIFY_EMAIL_TO"); from_addr = os.getenv("NOTIFY_EMAIL_FROM", smtp_user)
#     if not all([smtp_host, smtp_user, smtp_pass, to_addr]):
#         return {"success": False, "error": "Missing SMTP config"}
#     result = state.get("post_result", {}); platform = state.get("ats_platform", "unknown").title()
#     subject = f"✅ Job posted on {platform}: {state['job_title']}" if result.get("success") \
#               else f"❌ Job posting FAILED on {platform}: {state['job_title']}"
#     body = f"Job: {state['job_title']}\nID: {result.get('job_id')}\nURL: {result.get('url')}"
#     msg = MIMEText(body); msg["Subject"] = subject; msg["From"] = from_addr; msg["To"] = to_addr
#     with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as s:
#         s.starttls(); s.login(smtp_user, smtp_pass); s.sendmail(from_addr, [to_addr], msg.as_string())
#     return {"success": True}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def nav_to(page: str):
    st.session_state.page = page

def step_indicator(current: str):
    steps = [
        ("home",     "1", "Create JD"),
        ("review",   "2", "HR Review"),
        ("jobboard", "3", "Job Board"),
    ]
    states_map = {"home": 0, "review": 1, "jobboard": 2, "dashboard": 3}
    cur_idx = states_map.get(current, 0)

    html = '<div class="step-bar">'
    for i, (key, num, label) in enumerate(steps):
        idx = states_map[key]
        if idx < cur_idx:
            dot_cls = "done"; dot_inner = "✓"
        elif idx == cur_idx:
            dot_cls = "active"; dot_inner = num
        else:
            dot_cls = "waiting"; dot_inner = num

        html += f'<div class="step"><div class="step-dot {dot_cls}">{dot_inner}</div>'
        html += f'<span style="color:{"#0F172A" if idx==cur_idx else "#64748B"};font-weight:{"600" if idx==cur_idx else "400"}">{label}</span></div>'
        if i < len(steps) - 1:
            line_cls = "done" if cur_idx > idx else ""
            html += f'<div class="step-line {line_cls}"></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

def badge(text: str, colour: str = "blue"):
    return f'<span class="badge badge-{colour}">{text}</span>'

def time_since(ts: float) -> str:
    diff = time.time() - ts
    if diff < 60:   return "just now"
    if diff < 3600: return f"{int(diff//60)}m ago"
    return f"{int(diff//3600)}h ago"

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1.25rem 0 1rem;">
      <div style="font-size:1.3rem;font-weight:800;color:#fff;letter-spacing:-.01em;">
        💼 TalentFlow
      </div>
      <div style="font-size:.75rem;color:#94A3B8;margin-top:.2rem;">HR Recruitment Agent</div>
    </div>
    <hr style="border-color:#1E293B;margin:.5rem 0 1rem;">
    """, unsafe_allow_html=True)

    pages = [
        ("🏠", "home",      "Create JD"),
        ("📋", "review",    "HR Review"),
        ("🌐", "jobboard",  "Job Board"),
        ("📊", "dashboard", "Dashboard"),
    ]
    for icon, key, label in pages:
        active = "active" if st.session_state.page == key else ""
        if st.button(f"{icon}  {label}", key=f"nav_{key}",
                     use_container_width=True,
                     type="primary" if active else "secondary"):
            nav_to(key)

    st.markdown("<hr style='border-color:#1E293B;margin:1.2rem 0;'>", unsafe_allow_html=True)

    # Quick stats
    total = len(st.session_state.posted_jobs)
    approved = sum(1 for j in st.session_state.posted_jobs if j.get("status") == "approved")
    st.markdown(f"""
    <div style="font-size:.7rem;color:#64748B;letter-spacing:.08em;text-transform:uppercase;margin-bottom:.6rem;">
      Session Stats
    </div>
    <div style="display:flex;gap:.75rem;">
      <div style="flex:1;background:#1E293B;border-radius:8px;padding:.6rem;text-align:center;">
        <div style="font-size:1.2rem;font-weight:700;color:#fff;">{total}</div>
        <div style="font-size:.65rem;color:#64748B;">Total</div>
      </div>
      <div style="flex:1;background:#1E293B;border-radius:8px;padding:.6rem;text-align:center;">
        <div style="font-size:1.2rem;font-weight:700;color:#10B981;">{approved}</div>
        <div style="font-size:.65rem;color:#64748B;">Posted</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1E293B;margin:1.2rem 0;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:.7rem;color:#475569;padding-bottom:.5rem;">
      Powered by LangGraph + Mistral-7B<br>
      <span style="color:#334155;">HuggingFace Serverless API</span>
    </div>
    """, unsafe_allow_html=True)

    hf_token_input = st.text_input(
        "HF Token (optional)",
        type="password",
        placeholder="hf_...",
        help="Leave blank to use demo mode (no API call)"
    )
    if hf_token_input:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token_input

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: HOME — Create JD
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.page == "home":
    st.markdown("""
    <div class="page-header">
      <h1>Create Job Description</h1>
      <p>Fill in the role details — our AI agent will draft a professional JD instantly</p>
    </div>
    """, unsafe_allow_html=True)

    step_indicator("home")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 📝 Role Details")

        c1, c2 = st.columns(2)
        with c1:
            job_title = st.text_input("Job Title *",
                value=st.session_state.job_title,
                placeholder="e.g. Senior Python Engineer")
        with c2:
            company_name = st.text_input("Company Name *",
                value=st.session_state.company_name,
                placeholder="e.g. Example Company")

        c3, c4 = st.columns(2)
        with c3:
            location = st.text_input("Location *",
                value=st.session_state.location,
                placeholder="e.g. Bangalore / Remote")
        with c4:
            job_type = st.selectbox("Employment Type",
                ["Full-time", "Part-time", "Contract", "Internship", "Freelance"],
                index=["Full-time","Part-time","Contract","Internship","Freelance"]
                      .index(st.session_state.job_type)
                      if st.session_state.job_type in
                         ["Full-time","Part-time","Contract","Internship","Freelance"] else 0)

        c5, c6 = st.columns(2)
        with c5:
            experience_level = st.selectbox("Experience Level",
                ["Intern","Entry-level","Mid-level","Senior","Lead","Manager","Director"],
                index=["Intern","Entry-level","Mid-level","Senior","Lead","Manager","Director"]
                      .index(st.session_state.experience_level)
                      if st.session_state.experience_level in
                         ["Intern","Entry-level","Mid-level","Senior","Lead","Manager","Director"] else 2)
        with c6:
            skills_input = st.text_input("Key Skills (comma separated)",
                value=", ".join(st.session_state.key_skills),
                placeholder="Python, FastAPI, PostgreSQL, AWS")

        additional_notes = st.text_area("Additional Notes",
            value=st.session_state.additional_notes,
            placeholder="Salary range, specific team info, culture notes...",
            height=90)

        st.markdown('</div>', unsafe_allow_html=True)

        # Validation + Generate
        can_generate = bool(job_title and company_name and location)

        if not can_generate:
            st.info("💡 Fill in Job Title, Company Name, and Location to generate.")

        btn_col, _ = st.columns([1, 2])
        with btn_col:
            generate_clicked = st.button(
                "✨ Generate JD",
                type="primary",
                use_container_width=True,
                disabled=not can_generate
            )

        if generate_clicked and can_generate:
            # Save inputs to session
            st.session_state.job_title       = job_title
            st.session_state.company_name    = company_name
            st.session_state.location        = location
            st.session_state.job_type        = job_type
            st.session_state.experience_level = experience_level
            st.session_state.key_skills      = [s.strip() for s in skills_input.split(",") if s.strip()]
            st.session_state.additional_notes = additional_notes
            st.session_state.generated_jd    = ""
            st.session_state.hitl_decision   = ""

            with st.spinner("🤖 LangGraph agent generating JD with Mistral-7B..."):
                if LANGGRAPH_AVAILABLE:
                    try:
                        graph  = build_jd_graph()
                        config = {"configurable": {"thread_id": f"jd-{int(time.time())}"}}
                        init_state = {
                            "messages":         [HumanMessage(content=f"Generate JD for {job_title}")],
                            "job_title":         st.session_state.job_title,
                            "company_name":      st.session_state.company_name,
                            "location":          st.session_state.location,
                            "job_type":          st.session_state.job_type,
                            "experience_level":  st.session_state.experience_level,
                            "key_skills":        st.session_state.key_skills,
                            "additional_notes":  st.session_state.additional_notes,
                            "generated_jd":      "",
                        }
                        result = graph.invoke(init_state, config=config)
                        st.session_state.generated_jd = result["generated_jd"]
                        st.session_state.final_jd     = result["generated_jd"]
                    except Exception as e:
                        st.error(f"LangGraph error: {e}")
                        st.session_state.generated_jd = ""
                else:
                    st.warning("LangGraph not available. Install requirements.")

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 👁 JD Preview")

        if st.session_state.generated_jd:
            st.markdown(
                f'<div class="jd-box">{st.session_state.generated_jd}</div>',
                unsafe_allow_html=True
            )
            st.markdown("<br>", unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("📋 Go to Review →", type="primary", use_container_width=True):
                    nav_to("review")
                    st.rerun()
            with col_b:
                if st.button("🔄 Regenerate", use_container_width=True):
                    st.session_state.generated_jd = ""
                    st.rerun()
        else:
            st.markdown("""
            <div style="text-align:center;padding:3rem 1rem;color:#94A3B8;">
              <div style="font-size:2.5rem;margin-bottom:.75rem;">📄</div>
              <div style="font-size:.9rem;">Your generated JD will appear here</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Tips card
        st.markdown("""
        <div class="card" style="background:#EFF6FF;border-color:#BFDBFE;">
          <div style="font-size:.8rem;font-weight:600;color:#1E40AF;margin-bottom:.5rem;">
            💡 Tips for a great JD
          </div>
          <div style="font-size:.78rem;color:#3730A3;line-height:1.7;">
            • Be specific with skills — avoid generic terms<br>
            • Add salary range to increase applicants by 30%<br>
            • Mention remote/hybrid clearly<br>
            • Include company culture in Additional Notes
          </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: REVIEW — HITL
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.page == "review":
    st.markdown("""
    <div class="page-header">
      <h1>HR Review — Human in the Loop</h1>
      <p>Read the generated JD carefully, edit if needed, then approve or reject</p>
    </div>
    """, unsafe_allow_html=True)

    step_indicator("review")

    if not st.session_state.generated_jd:
        st.warning("⚠️ No JD generated yet. Go to **Create JD** first.")
        if st.button("← Back to Create JD"):
            nav_to("home")
            st.rerun()
        st.stop()

    # Info bar
    info_cols = st.columns(4)
    info_items = [
        ("🏢", "Role",       st.session_state.job_title),
        ("🏗", "Company",    st.session_state.company_name),
        ("📍", "Location",   st.session_state.location),
        ("⏱",  "Type",       st.session_state.job_type),
    ]
    for col, (icon, label, value) in zip(info_cols, info_items):
        with col:
            st.markdown(f"""
            <div class="card" style="padding:.9rem 1.1rem;margin-bottom:1rem;">
              <div style="font-size:.7rem;color:#64748B;text-transform:uppercase;
                          letter-spacing:.06em;">{icon} {label}</div>
              <div style="font-weight:600;font-size:.92rem;color:#0F172A;
                          margin-top:.2rem;">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 📄 Job Description")

        if st.session_state.hitl_decision == "":
            # Editable view
            edited_jd = st.text_area(
                "Review and edit the JD below:",
                value=st.session_state.generated_jd,
                height=420,
                label_visibility="collapsed"
            )
            st.session_state.final_jd = edited_jd
        else:
            # Already decided — show read-only
            st.markdown(
                f'<div class="jd-box">{st.session_state.final_jd}</div>',
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### ✋ HR Decision")

        if st.session_state.hitl_decision == "":
            st.markdown("""
            <div style="font-size:.85rem;color:#64748B;margin-bottom:1.25rem;line-height:1.6;">
              Review the JD on the left. You can edit it directly in the text box.
              When ready, choose your action below.
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**What would you like to do?**")
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("✅  Approve & Post", type="primary", use_container_width=True):
                st.session_state.hitl_decision = "approve"
                st.session_state.post_time = time.time()
                # Save to posted jobs history
                st.session_state.posted_jobs.append({
                    "title":       st.session_state.job_title,
                    "company":     st.session_state.company_name,
                    "location":    st.session_state.location,
                    "job_type":    st.session_state.job_type,
                    "experience":  st.session_state.experience_level,
                    "skills":      st.session_state.key_skills,
                    "jd":          st.session_state.final_jd,
                    "status":      "approved",
                    "timestamp":   time.time(),
                    "id":          f"JOB-{int(time.time())}"
                })
                st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("🔄  Regenerate JD", use_container_width=True):
                st.session_state.generated_jd = ""
                nav_to("home")
                st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("❌  Reject", use_container_width=True):
                st.session_state.hitl_decision = "reject"
                st.session_state.posted_jobs.append({
                    "title":     st.session_state.job_title,
                    "company":   st.session_state.company_name,
                    "location":  st.session_state.location,
                    "job_type":  st.session_state.job_type,
                    "experience": st.session_state.experience_level,
                    "skills":    st.session_state.key_skills,
                    "jd":        st.session_state.final_jd,
                    "status":    "rejected",
                    "timestamp": time.time(),
                    "id":        f"JOB-{int(time.time())}"
                })
                st.rerun()

        elif st.session_state.hitl_decision == "approve":
            st.markdown(f"""
            <div style="background:#D1FAE5;border:1px solid #6EE7B7;border-radius:10px;
                        padding:1.25rem 1.5rem;text-align:center;">
              <div style="font-size:1.75rem;margin-bottom:.4rem;">✅</div>
              <div style="font-weight:700;color:#065F46;font-size:1rem;">JD Approved!</div>
              <div style="color:#047857;font-size:.82rem;margin-top:.3rem;">
                Job posted to the board
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("🌐 View on Job Board →", type="primary", use_container_width=True):
                nav_to("jobboard")
                st.rerun()

            if st.button("📊 View Dashboard", use_container_width=True):
                nav_to("dashboard")
                st.rerun()

        elif st.session_state.hitl_decision == "reject":
            st.markdown("""
            <div style="background:#FEE2E2;border:1px solid #FCA5A5;border-radius:10px;
                        padding:1.25rem 1.5rem;text-align:center;">
              <div style="font-size:1.75rem;margin-bottom:.4rem;">❌</div>
              <div style="font-weight:700;color:#991B1B;font-size:1rem;">JD Rejected</div>
              <div style="color:#B91C1C;font-size:.82rem;margin-top:.3rem;">
                This JD will not be posted
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("← Create a New JD", use_container_width=True):
                for k in ["generated_jd","final_jd","hitl_decision","job_title",
                          "company_name","location","key_skills","additional_notes"]:
                    st.session_state[k] = "" if isinstance(st.session_state[k], str) else []
                nav_to("home")
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

        # JD Stats card
        if st.session_state.final_jd:
            wc = len(st.session_state.final_jd.split())
            cc = len(st.session_state.final_jd)
            st.markdown(f"""
            <div class="card" style="margin-top:0;">
              <div style="font-size:.8rem;font-weight:600;color:#475569;margin-bottom:.75rem;">
                📏 JD Statistics
              </div>
              <div style="display:flex;gap:1rem;">
                <div style="flex:1;text-align:center;">
                  <div style="font-size:1.3rem;font-weight:700;color:#2563EB;">{wc}</div>
                  <div style="font-size:.7rem;color:#94A3B8;">words</div>
                </div>
                <div style="flex:1;text-align:center;">
                  <div style="font-size:1.3rem;font-weight:700;color:#2563EB;">{cc}</div>
                  <div style="font-size:.7rem;color:#94A3B8;">chars</div>
                </div>
                <div style="flex:1;text-align:center;">
                  <div style="font-size:1.3rem;font-weight:700;color:#2563EB;">
                    {max(1, round(wc/200))}
                  </div>
                  <div style="font-size:.7rem;color:#94A3B8;">min read</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: JOB BOARD — Mock Platform (opens after approval)
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.page == "jobboard":

    # ── Fake platform header ──────────────────────────────────────────────────
    st.markdown("""
    <div style="background:#fff;border-bottom:1px solid #E2E8F0;
                padding:1rem 2rem;margin:-1rem -1rem 2rem;
                display:flex;align-items:center;gap:1rem;">
      <div style="font-size:1.4rem;font-weight:800;color:#2563EB;letter-spacing:-.02em;">
        🌐 HireHub
      </div>
      <div style="font-size:.78rem;color:#64748B;
                  background:#F1F5F9;padding:.25rem .75rem;border-radius:999px;">
        Beta Platform — Replica UI
      </div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.posted_jobs or \
       not any(j["status"] == "approved" for j in st.session_state.posted_jobs):
        st.info("No approved jobs yet. Approve a JD from the Review page first.")
        if st.button("← Back to Review"):
            nav_to("review")
            st.rerun()
        st.stop()

    # ── Platform Search Bar ───────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1E40AF,#3B82F6);
                border-radius:12px;padding:2rem;margin-bottom:2rem;color:#fff;">
      <h2 style="margin:0 0 .5rem;font-size:1.5rem;">Find your next opportunity</h2>
      <p style="margin:0;opacity:.85;font-size:.9rem;">
        Browsing <strong>{count}</strong> live listings
      </p>
    </div>
    """.format(count=sum(1 for j in st.session_state.posted_jobs if j["status"] == "approved")),
    unsafe_allow_html=True)

    search_c, filter_c = st.columns([3, 1])
    with search_c:
        search_q = st.text_input("", placeholder="🔍  Search jobs, skills, company...",
                                 label_visibility="collapsed")
    with filter_c:
        filter_type = st.selectbox("", ["All Types", "Full-time", "Part-time",
                                        "Contract", "Internship"],
                                   label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)

    approved_jobs = [j for j in st.session_state.posted_jobs if j["status"] == "approved"]

    # Filter
    if search_q:
        approved_jobs = [j for j in approved_jobs if
                         search_q.lower() in j["title"].lower() or
                         search_q.lower() in j["company"].lower() or
                         any(search_q.lower() in s.lower() for s in j.get("skills", []))]
    if filter_type != "All Types":
        approved_jobs = [j for j in approved_jobs if j.get("job_type") == filter_type]

    if not approved_jobs:
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:#94A3B8;">
          <div style="font-size:2.5rem;margin-bottom:.75rem;">🔍</div>
          <div>No jobs match your search</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for job in reversed(approved_jobs):  # newest first
            skills_html = "".join(
                f'<span style="background:#EFF6FF;color:#1E40AF;border-radius:999px;'
                f'padding:.15rem .6rem;font-size:.72rem;font-weight:600;'
                f'margin-right:.3rem;">{s}</span>'
                for s in job.get("skills", [])[:5]
            )
            time_label = time_since(job["timestamp"])
            initials = "".join(w[0] for w in job["company"].split()[:2]).upper()

            # Expandable job card
            with st.expander(
                f"**{job['title']}** — {job['company']}   |   📍 {job['location']}   "
                f"|   ⏱ {job['job_type']}   |   🕐 {time_label}",
                expanded=(approved_jobs.index(job) == len(approved_jobs) - 1)
            ):
                top_l, top_r = st.columns([3, 1])

                with top_l:
                    st.markdown(f"""
                    <div style="display:flex;align-items:flex-start;gap:1rem;margin-bottom:1rem;">
                      <div style="width:52px;height:52px;background:#EFF6FF;
                                  border-radius:10px;display:flex;align-items:center;
                                  justify-content:center;font-weight:800;color:#1E40AF;
                                  font-size:1.1rem;flex-shrink:0;">{initials}</div>
                      <div>
                        <div style="font-size:1.15rem;font-weight:700;color:#0F172A;">
                          {job['title']}
                        </div>
                        <div style="font-size:.85rem;color:#64748B;margin-top:.15rem;">
                          {job['company']} &nbsp;·&nbsp; {job['location']} &nbsp;·&nbsp;
                          {job['experience']}
                        </div>
                        <div style="margin-top:.5rem;">{skills_html}</div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Full JD rendered with markdown
                    st.markdown("---")
                    st.markdown(job["jd"])

                with top_r:
                    st.markdown(f"""
                    <div style="background:#F8FAFC;border:1px solid #E2E8F0;
                                border-radius:10px;padding:1.1rem;text-align:center;">
                      <div style="font-size:.7rem;color:#64748B;margin-bottom:.3rem;">
                        Job ID
                      </div>
                      <div style="font-family:monospace;font-size:.8rem;
                                  color:#2563EB;font-weight:600;">{job['id']}</div>
                      <hr style="border-color:#E2E8F0;margin:.75rem 0;">
                      <div style="font-size:.7rem;color:#64748B;margin-bottom:.3rem;">
                        Posted
                      </div>
                      <div style="font-size:.8rem;color:#0F172A;font-weight:600;">
                        {time_label}
                      </div>
                      <hr style="border-color:#E2E8F0;margin:.75rem 0;">
                      <div style="background:#D1FAE5;border-radius:999px;
                                  padding:.25rem .7rem;font-size:.72rem;
                                  font-weight:600;color:#065F46;">
                        ● LIVE
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.button("📩 Apply Now", key=f"apply_{job['id']}",
                              use_container_width=True, type="primary")
                    st.button("🔖 Save Job", key=f"save_{job['id']}",
                              use_container_width=True)
                    st.button("📤 Share", key=f"share_{job['id']}",
                              use_container_width=True)

    # ── Bottom nav ────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("← Back to Review", use_container_width=True):
            nav_to("review")
            st.rerun()
    with b2:
        if st.button("📊 Dashboard", use_container_width=True):
            nav_to("dashboard")
            st.rerun()
    with b3:
        if st.button("➕ Post Another Job", type="primary", use_container_width=True):
            for k in ["generated_jd","final_jd","hitl_decision","job_title",
                      "company_name","location","key_skills","additional_notes"]:
                st.session_state[k] = "" if isinstance(st.session_state[k], str) else []
            nav_to("home")
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
# elif st.session_state.page == "dashboard":
#     st.markdown("""
#     <div class="page-header">
#       <h1>📊 Dashboard</h1>
#       <p>All JDs generated and actioned in this session</p>
#     </div>
#     """, unsafe_allow_html=True)

#     jobs = st.session_state.posted_jobs
#     total    = len(jobs)
#     approved = sum(1 for j in jobs if j["status"] == "approved")
#     rejected = sum(1 for j in jobs if j["status"] == "rejected")

#     m1, m2, m3, m4 = st.columns(4)
#     for col, val, lbl, colour in [
#         (m1, total,    "Total JDs",     "#2563EB"),
#         (m2, approved, "Approved",      "#10B981"),
#         (m3, rejected, "Rejected",      "#EF4444"),
#         (m4, f"{round((approved/total*100) if total else 0)}%", "Approval Rate", "#F59E0B"),
#     ]:
#         with col:
#             st.markdown(f"""
#             <div class="metric-tile">
#               <div class="val" style="color:{colour};">{val}</div>
#               <div class="lbl">{lbl}</div>
#             </div>
#             """, unsafe_allow_html=True)

#     st.markdown("<br>", unsafe_allow_html=True)

#     if not jobs:
#         st.markdown("""
#         <div class="card" style="text-align:center;padding:3rem;color:#94A3B8;">
#           <div style="font-size:2.5rem;margin-bottom:.75rem;">📋</div>
#           <div>No JDs generated yet in this session</div>
#         </div>
#         """, unsafe_allow_html=True)
#     else:
#         st.markdown("#### History")
#         for job in reversed(jobs):
#             status_colour = "green" if job["status"] == "approved" else "red"
#             status_icon   = "✅" if job["status"] == "approved" else "❌"
#             skills_str = ", ".join(job.get("skills", [])[:4]) or "—"

#             with st.expander(
#                 f"{status_icon}  {job['title']} @ {job['company']} — {time_since(job['timestamp'])}",
#                 expanded=False
#             ):
#                 c1, c2 = st.columns([2, 1])
#                 with c1:
#                     st.markdown(f"""
#                     <div style="font-size:.85rem;color:#475569;line-height:1.9;">
#                       <strong>ID:</strong> <code>{job['id']}</code><br>
#                       <strong>Location:</strong> {job['location']}<br>
#                       <strong>Type:</strong> {job['job_type']}<br>
#                       <strong>Experience:</strong> {job['experience']}<br>
#                       <strong>Skills:</strong> {skills_str}
#                     </div>
#                     """, unsafe_allow_html=True)
#                 with c2:
#                     badge_html = (
#                         f'<span class="badge badge-{status_colour}">'
#                         f'{job["status"].upper()}</span>'
#                     )
#                     st.markdown(badge_html, unsafe_allow_html=True)
#                     if job["status"] == "approved":
#                         if st.button("View on Board", key=f"dash_view_{job['id']}",
#                                      use_container_width=True):
#                             nav_to("jobboard")
#                             st.rerun()

#                 st.markdown("---")
#                 with st.expander("View full JD text"):
#                     st.text(job["jd"])

#     st.markdown("<br>", unsafe_allow_html=True)
#     if st.button("➕ Create New JD", type="primary"):
#         for k in ["generated_jd","final_jd","hitl_decision","job_title",
#                   "company_name","location","key_skills","additional_notes"]:
#             st.session_state[k] = "" if isinstance(st.session_state[k], str) else []
#         nav_to("home")
#         st.rerun()