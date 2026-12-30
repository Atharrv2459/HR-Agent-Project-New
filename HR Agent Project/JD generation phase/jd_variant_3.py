import os
import time
import streamlit as st
from dotenv import load_dotenv
import smtplib
from email.mime.text import MIMEText
load_dotenv()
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
 


st.set_page_config(
    page_title="HR Recruitment Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
# ─────────────────────────────────────────────────────────────────────────────

# SESSION STATE INITIALISATION

# ─────────────────────────────────────────────────────────────────────────────

DEFAULTS = {
    "page":             "home",
    "generated_jd":     "",
    "final_jd":         "",
    "job_title":        "",
    "company_name":     "",
    "location":         "",
    "job_type":         "Full-time",
    "experience_level": "Mid-level",
    "key_skills":       [],
    "additional_notes": "",
    "hr_email":         "",
    "email_status":     "",
    "hitl_decision":    "",
    "posted_jobs":      [],
    "generating":       False,
    "post_time":        "",

}

for k, v in DEFAULTS.items():

    if k not in st.session_state:

        st.session_state[k] = v
 
# ─────────────────────────────────────────────────────────────────────────────

# LANGGRAPH — STATE & GRAPH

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
        final_jd:          str
        hr_email:          str
        email_status:      str

    def generate_jd_node(state: State) -> State:

        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

        if not hf_token:

            demo_jd = f"""**{state['job_title']}** — {state['company_name']}

Location: {state['location']}  |  {state['job_type']}  |  {state['experience_level']}
 
**About the Role**

We are looking for a talented {state['job_title']} to join our growing team at {state['company_name']}. You will work on challenging problems and collaborate with a world-class team in a fast-paced environment.
 
**Key Responsibilities**

- Design and develop high-quality solutions aligned with business objectives

- Collaborate cross-functionally with product, design, and engineering teams

- Mentor junior team members and contribute to best practices

- Own delivery from concept through production

- Participate in code reviews and architecture discussions

- Drive continuous improvement in processes and tooling
 
**Required Qualifications**

- {state['experience_level']} experience in a relevant role

- Strong proficiency in: {', '.join(state['key_skills']) if state['key_skills'] else 'core technical skills'}

- Excellent communication and problem-solving skills

- Experience working in agile environments

- Strong attention to detail and quality
 
**Nice to Have**

- Experience in a high-growth startup environment

- Contributions to open-source projects

- Domain knowledge relevant to our industry
 
**What We Offer**

- Competitive compensation and equity package

- Flexible hybrid / remote work model

- Health, dental, and vision insurance

- Annual learning & development budget
 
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

Location: [Location]  |  [Type]  |  [Experience]
 
**About the Role**

[3-4 sentences]
 
**Key Responsibilities**

- [6 bullet points]
 
**Required Qualifications**

- [5 bullet points]
 
**Nice to Have**

- [3 bullet points]
 
**What We Offer**

- [4 bullet points]
 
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

        return  g.compile(checkpointer=MemorySaver())
 
 
 
#  ---------------------------------------
# Send JD to HR email node and graph definition
# ----------------------------------------



def send_email_node(state):

    smtp_host     = os.getenv("SMTP_HOST")
    smtp_port     = int(os.getenv("SMTP_PORT", "587"))
    smtp_user     = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")
    recipient     = state["hr_email"]
    subject       = f"JD Posted Successfully - {state['job_title']}"

    body = f"""Hello HR,
 
Your Job Description has been approved and posted successfully.
 
Job Title: {state['job_title']}

Company: {state['company_name']}

Location: {state['location']}
 
Final Job Description:

{state['final_jd']}
 
Regards,

TalentFlow HR Agent"""
 
    try:

        msg = MIMEText(body)

        msg["Subject"] = subject

        msg["From"]    = smtp_user

        msg["To"]      = recipient

        with smtplib.SMTP(smtp_host, smtp_port) as server:

            server.starttls()

            server.login(smtp_user, smtp_password)

            server.send_message(msg)

        state["email_status"] = "success"

    except Exception as e:

        state["email_status"] = f"failed: {str(e)}"

    return state
 
 
def build_email_graph():

    g = StateGraph(State)

    g.add_node("send_email", send_email_node)

    g.set_entry_point("send_email")

    g.add_edge("send_email", END)

    return g.compile(checkpointer=MemorySaver())
 
 
# ─────────────────────────────────────────────────────────────────────────────

# HELPERS

# ─────────────────────────────────────────────────────────────────────────────

def nav_to(page: str):

    st.session_state.page = page
 
 
def time_since(ts: float) -> str:

    diff = time.time() - ts

    if diff < 60:   return "just now"

    if diff < 3600: return f"{int(diff // 60)}m ago"

    return f"{int(diff // 3600)}h ago"
 
 
def step_indicator(current: str):

    steps  = ["Create JD", "HR Review", "Job Board"]

    keys   = ["home",      "review",    "jobboard"]

    cur_i  = keys.index(current) if current in keys else 0

    cols   = st.columns(len(steps))

    for i, (col, label) in enumerate(zip(cols, steps)):

        with col:

            if i < cur_i:

                st.success(f"✓ {label}")

            elif i == cur_i:

                st.info(f"▶ {label}")

            else:

                st.markdown(f"○ {label}")
 
 
# ─────────────────────────────────────────────────────────────────────────────

# SIDEBAR

# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:

    st.title("HR Recruitment Agent")

    st.divider()
 
    pages = [("home", "Create JD"), ("review", "HR Review"), ("jobboard", "Job Board")]

    for key, label in pages:

        if st.button(label, key=f"nav_{key}", use_container_width=True,

                     type="primary" if st.session_state.page == key else "secondary"):

            nav_to(key)

            st.rerun()
 
    st.divider()
 
    total    = len(st.session_state.posted_jobs)

    approved = sum(1 for j in st.session_state.posted_jobs if j.get("status") == "approved")

    st.subheader("Session Stats")

    c1, c2 = st.columns(2)

    c1.metric("Total", total)

    c2.metric("Posted", approved)
 
    st.divider()

    hf_token_input = st.text_input(

        "HuggingFace Token (optional)",

        type="password",

        placeholder="hf_...",

        help="Leave blank to use demo mode — no API call needed"

    )

    if hf_token_input:

        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token_input
 
 
# ─────────────────────────────────────────────────────────────────────────────

# PAGE: HOME — Create JD

# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.page == "home":

    st.title("Create Job Description")

    st.caption("Fill in the role details — the AI agent will draft a professional JD instantly.")

    st.divider()
 
    step_indicator("home")

    st.divider()
 
    left, right = st.columns([1, 1], gap="large")
 
    with left:

        st.subheader("Role Details")
 
        c1, c2 = st.columns(2)

        with c1:

            job_title = st.text_input(

                "Job Title *",

                value=st.session_state.job_title,

                placeholder="e.g. Senior Python Engineer"

            )

        with c2:

            company_name = st.text_input(

                "Company Name *",

                value=st.session_state.company_name,

                placeholder="e.g. Example Company"

            )
 
        c3, c4 = st.columns(2)

        with c3:

            location = st.text_input(

                "Location *",

                value=st.session_state.location,

                placeholder="e.g. Bangalore"

            )

        with c4:

            job_type = st.selectbox(

                "Employment Type",

                ["Full-time", "Part-time", "Contract", "Internship", "Freelance"],

                index=["Full-time", "Part-time", "Contract", "Internship", "Freelance"]

                      .index(st.session_state.job_type)

                      if st.session_state.job_type in

                         ["Full-time", "Part-time", "Contract", "Internship", "Freelance"] else 0

            )
 
        c5, c6 = st.columns(2)

        with c5:

            experience_level = st.selectbox(

                "Experience Level",

                ["Intern", "Entry-level", "Mid-level", "Senior", "Lead", "Manager", "Director"],

                index=["Intern", "Entry-level", "Mid-level", "Senior", "Lead", "Manager", "Director"]

                      .index(st.session_state.experience_level)

                      if st.session_state.experience_level in

                         ["Intern", "Entry-level", "Mid-level", "Senior", "Lead", "Manager", "Director"] else 2

            )

        with c6:

            skills_input = st.text_input(

                "Key Skills (comma separated)",

                value=", ".join(st.session_state.key_skills),

                placeholder="Python, FastAPI, PostgreSQL, AWS"

            )
 
        additional_notes = st.text_area(

            "Additional Notes",

            value=st.session_state.additional_notes,

            placeholder="Salary range, team info, culture notes...",

            height=90

        )
 
        hr_email = st.text_input(

            "HR Email *",

            value=st.session_state.hr_email,

            placeholder="hr@example.com"

        )
 
        can_generate = bool(job_title and company_name and location)
 
        if not can_generate:

            st.warning("Fill in Job Title, Company Name, and Location to generate a JD.")
 
        generate_clicked = st.button(

            "Generate JD",

            type="primary",

            use_container_width=True,

            disabled=not can_generate

        )
 
    with right:

        st.subheader("JD Preview")
 
        if generate_clicked and can_generate:

            st.session_state.job_title        = job_title

            st.session_state.company_name     = company_name

            st.session_state.location         = location

            st.session_state.job_type         = job_type

            st.session_state.experience_level = experience_level

            st.session_state.key_skills       = [s.strip() for s in skills_input.split(",") if s.strip()]

            st.session_state.additional_notes = additional_notes

            st.session_state.hr_email         = hr_email

            st.session_state.generated_jd     = ""

            st.session_state.hitl_decision    = ""
 
            with st.spinner("AI agent generating JD..."):

                if LANGGRAPH_AVAILABLE:

                    try:

                        graph  = build_jd_graph()

                        config = {"configurable": {"thread_id": f"jd-{int(time.time())}"}}

                        init_state = {

                            "messages":        [HumanMessage(content=f"Generate JD for {job_title}")],

                            "job_title":        st.session_state.job_title,

                            "company_name":     st.session_state.company_name,

                            "location":         st.session_state.location,

                            "job_type":         st.session_state.job_type,

                            "experience_level": st.session_state.experience_level,

                            "key_skills":       st.session_state.key_skills,

                            "additional_notes": st.session_state.additional_notes,

                            "generated_jd":     "",

                        }

                        result = graph.invoke(init_state, config=config)

                        st.session_state.generated_jd = result["generated_jd"]

                        st.session_state.final_jd     = result["generated_jd"]

                    except Exception as e:

                        st.error(f"LangGraph error: {e}")

                        st.session_state.generated_jd = ""

                else:

                    st.warning("LangGraph not installed. Please install requirements.")
 
        if st.session_state.generated_jd:

            st.markdown(st.session_state.generated_jd)

            st.divider()
 
            col_a, col_b = st.columns(2)

            with col_a:

                if st.button("Go to Review →", type="primary", use_container_width=True):

                    nav_to("review")

                    st.rerun()

            with col_b:

                if st.button("Regenerate", use_container_width=True):

                    st.session_state.generated_jd = ""

                    st.rerun()

        else:

            st.info("Your generated JD will appear here once you click Generate JD.")
 
 
# ─────────────────────────────────────────────────────────────────────────────

# PAGE: REVIEW — HITL

# ─────────────────────────────────────────────────────────────────────────────

elif st.session_state.page == "review":

    st.title("HR Review — Human in the Loop")

    st.caption("Read the generated JD, edit if needed, then approve or reject.")

    st.divider()
 
    step_indicator("review")

    st.divider()
 
    if not st.session_state.generated_jd:

        st.warning("No JD generated yet. Go to **Create JD** first.")

        if st.button("← Back to Create JD"):

            nav_to("home")

            st.rerun()

        st.stop()
 
    # Role info summary

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Role",     st.session_state.job_title)

    c2.metric("Company",  st.session_state.company_name)

    c3.metric("Location", st.session_state.location)

    c4.metric("Type",     st.session_state.job_type)
 
    st.divider()
 
    left, right = st.columns([3, 2], gap="large")
 
    with left:

        st.subheader("Job Description")
 
        if st.session_state.hitl_decision == "":

            edited_jd = st.text_area(

                "Review and edit the JD below:",

                value=st.session_state.generated_jd,

                height=480,

                label_visibility="visible"

            )

            st.session_state.final_jd = edited_jd

        else:

            st.markdown(st.session_state.final_jd)
 
    with right:

        st.subheader("HR Decision")
 
        if st.session_state.hitl_decision == "":

            st.info("Review the JD on the left. Edit it directly if needed, then choose your action.")

            st.divider()
 
            if st.button("Approve & Post", type="primary", use_container_width=True):

                st.session_state.hitl_decision = "approve"

                st.session_state.post_time     = time.time()
 
                with st.spinner("Sending confirmation email..."):

                    try:

                        email_graph  = build_email_graph()

                        email_state  = {

                            "messages":        [],

                            "job_title":        st.session_state.job_title,

                            "company_name":     st.session_state.company_name,

                            "location":         st.session_state.location,

                            "job_type":         st.session_state.job_type,

                            "experience_level": st.session_state.experience_level,

                            "key_skills":       st.session_state.key_skills,

                            "additional_notes": st.session_state.additional_notes,

                            "generated_jd":     st.session_state.generated_jd,

                            "final_jd":         st.session_state.final_jd,

                            "hr_email":         st.session_state.hr_email,

                            "email_status":     ""

                        }

                        email_config = {"configurable": {"thread_id": f"email-{int(time.time())}"}}

                        result = email_graph.invoke(email_state, config=email_config)

                        st.session_state.email_status = result["email_status"]

                    except Exception as e:

                        st.session_state.email_status = f"failed: {str(e)}"
 
                st.session_state.posted_jobs.append({

                    "title":     st.session_state.job_title,

                    "company":   st.session_state.company_name,

                    "location":  st.session_state.location,

                    "job_type":  st.session_state.job_type,

                    "experience": st.session_state.experience_level,

                    "skills":    st.session_state.key_skills,

                    "jd":        st.session_state.final_jd,

                    "status":    "approved",

                    "timestamp": time.time(),

                    "id":        f"JOB-{int(time.time())}"

                })

                st.rerun()
 
            st.divider()
 
            if st.button("Regenerate JD", use_container_width=True):

                st.session_state.generated_jd = ""

                nav_to("home")

                st.rerun()
 
            if st.button("Reject JD", use_container_width=True):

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

            st.success("JD Approved! Job has been posted to the board.")
 
            if st.session_state.email_status == "success":

                st.success(f"Confirmation email sent to {st.session_state.hr_email}")

            elif st.session_state.email_status.startswith("failed"):

                st.warning(f"Email not sent (check SMTP config): {st.session_state.email_status}")
 
            st.divider()

            if st.button("View on Job Board →", type="primary", use_container_width=True):

                nav_to("jobboard")

                st.rerun()
 
        elif st.session_state.hitl_decision == "reject":

            st.error("JD Rejected — this posting will not go live.")

            st.divider()

            if st.button("← Create a New JD", use_container_width=True):

                for k in ["generated_jd", "final_jd", "hitl_decision", "job_title",

                          "company_name", "location", "key_skills", "additional_notes"]:

                    st.session_state[k] = "" if isinstance(st.session_state[k], str) else []

                nav_to("home")

                st.rerun()
 
        # JD Stats

        if st.session_state.final_jd:

            st.divider()

            st.subheader("JD Statistics")

            wc = len(st.session_state.final_jd.split())

            cc = len(st.session_state.final_jd)

            s1, s2, s3 = st.columns(3)

            s1.metric("Words",    wc)

            s2.metric("Chars",    cc)

            s3.metric("Min Read", max(1, round(wc / 200)))
 
 
# ─────────────────────────────────────────────────────────────────────────────

# PAGE: JOB BOARD

# ─────────────────────────────────────────────────────────────────────────────

elif st.session_state.page == "jobboard":

    st.title("Jobs Approved and Posted")

    st.divider()
 
    step_indicator("jobboard")

    st.divider()
 
    if not st.session_state.posted_jobs or \
        not any(j["status"] == "approved" for j in st.session_state.posted_jobs):
           st.info("No approved jobs yet. Approve a JD from the Review page first.")

    if st.button("← Back to Review"):
        nav_to("review")

        st.rerun()

        st.stop()
 
    # Search and filter

    approved_count = sum(1 for j in st.session_state.posted_jobs if j["status"] == "approved")

    st.subheader(f"Browsing {approved_count} live listing{'s' if approved_count != 1 else ''}")
 
    sc, fc = st.columns([3, 1])

    with sc:

        search_q = st.text_input(

            "Search",

            placeholder="Search jobs, skills, company...",

            label_visibility="collapsed"

        )

    with fc:

        filter_type = st.selectbox(

            "Filter",

            ["All Types", "Full-time", "Part-time", "Contract", "Internship"],

            label_visibility="collapsed"

        )
 
    st.divider()
 
    approved_jobs = [j for j in st.session_state.posted_jobs if j["status"] == "approved"]
 
    if search_q:

        approved_jobs = [j for j in approved_jobs if

                         search_q.lower() in j["title"].lower() or

                         search_q.lower() in j["company"].lower() or

                         any(search_q.lower() in s.lower() for s in j.get("skills", []))]

    if filter_type != "All Types":

        approved_jobs = [j for j in approved_jobs if j.get("job_type") == filter_type]
 
    if not approved_jobs:

        st.info("No jobs match your search. Try different keywords or clear the filter.")

    else:

        for job in reversed(approved_jobs):

            time_label = time_since(job["timestamp"])

            skills_str = "  |  ".join(job.get("skills", [])[:5]) if job.get("skills") else "—"
 
            with st.expander(

                f"**{job['title']}**  —  {job['company']}  |  {job['location']}  |  {job['job_type']}  |  {time_label}",

                expanded=(approved_jobs.index(job) == len(approved_jobs) - 1)

            ):

                detail_left, detail_right = st.columns([3, 1])
 
                with detail_left:

                    st.subheader(job["title"])

                    st.caption(f"{job['company']}  ·  {job['location']}  ·  {job['experience']}")
 
                    if job.get("skills"):

                        st.write("**Skills:**  " + "  |  ".join(job["skills"][:5]))
 
                    st.divider()

                    st.markdown(job["jd"])
 
                with detail_right:

                    st.metric("Job ID",   job["id"])

                    st.metric("Posted",   time_label)

                    st.metric("Status",   "LIVE")

                    st.divider()

                    st.button("Apply Now",  key=f"apply_{job['id']}", use_container_width=True, type="primary")

                    st.button("Save Job",   key=f"save_{job['id']}",  use_container_width=True)

                    st.button("Share",      key=f"share_{job['id']}", use_container_width=True)
 
    st.divider()

    b1, b2, b3 = st.columns(3)

    with b1:
        if st.button("← Back to Review", use_container_width=True):

            nav_to("review")

            st.rerun()
    with b3:

        if st.button("Post Another Job", type="primary", use_container_width=True):

            for k in ["generated_jd", "final_jd", "hitl_decision", "job_title",
                      "company_name", "location", "key_skills", "additional_notes"]:
                st.session_state[k] = "" if isinstance(st.session_state[k], str) else []
            nav_to("home")
            st.rerun()
 