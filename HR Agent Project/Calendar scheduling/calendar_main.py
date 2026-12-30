import os
import json
from pathlib import Path
import pickle
import uuid
import smtplib
import threading
import re
from email import message_from_bytes
import base64
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text      import MIMEText
from typing               import TypedDict, Literal
import uvicorn
from fastapi import FastAPI, HTTPException

from google_auth_oauthlib.flow    import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery    import build

from langchain_core.tools import tool
from langgraph.graph      import StateGraph, END
from dotenv import load_dotenv
load_dotenv()

SMTP_HOST     = os.getenv("SMTP_HOST",     "smtp.gmail.com")
SMTP_PORT     = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER     = os.getenv("SMTP_USER")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD")          # Never hardcoded



GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.readonly"
]


def load_candidates() -> dict[int, dict]:
    """Read candidate records from an ignored local JSON file."""
    path = Path(os.getenv("CANDIDATES_FILE", "candidates.local.json"))
    if not path.exists():
        return {}
    records = json.loads(path.read_text(encoding="utf-8"))
    candidates = {}
    for record in records:
        candidate_id = int(record["candidate_id"])
        candidates[candidate_id] = {
            **record,
            "candidate_id": candidate_id,
            "response": "",
            "event_id": "",
            "meet_link": "",
            "email_status": "",
            "status": "pending",
        }
    return candidates


candidates_db: dict[int, dict] = load_candidates()


class CandidateState(TypedDict):
    candidate_id:   int
    candidate_name: str
    candidate_email: str
    hr_email:       str
    interview_date: str
    start_time:     str
    end_time:       str
    response:       str     
    event_id:       str
    meet_link:      str
    email_status:   str


#Goog
def get_calendar_service():
    """
    Returns an authenticated Google Calendar API service client.
    Uses token.pickle for cached credentials; falls back to OAuth
    browser flow (credentials.json) on first run.
    """
    creds = None

    if os.path.exists("token.pickle"):
        with open("token.pickle", "rb") as f:
            creds = pickle.load(f)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow  = InstalledAppFlow.from_client_secrets_file("credentials.json", GOOGLE_SCOPES)
            creds = flow.run_local_server(port=0)

        with open("token.pickle", "wb") as f:
            pickle.dump(creds, f)

    return build("calendar", "v3", credentials=creds)


# ─────────────────────────────────────────────────────────────
# Tool 1 — Google Calendar
# ─────────────────────────────────────────────────────────────
@tool
def schedule_google_calendar_tool(
    candidate_name:  str,
    candidate_email: str,
    hr_email:        str,
    interview_date:  str,
    start_time:      str,
    end_time:        str,
) -> dict:
    """
    Create a Google Calendar event with a Google Meet link.
    Invites both candidate and HR. Returns event_id, event_link, meet_link.
    """
    service = get_calendar_service()

    event = {
        "summary":     f"Interview – {candidate_name}",
        "description": f"AI-scheduled interview via TalentFlow.\nCandidate: {candidate_name}",
        "start": {
            "dateTime": f"{interview_date}T{start_time}:00",
            "timeZone": "Asia/Kolkata",
        },
        "end": {
            "dateTime": f"{interview_date}T{end_time}:00",
            "timeZone": "Asia/Kolkata",
        },
        "attendees": [
            {"email": candidate_email},
            {"email": hr_email},
        ],
        "conferenceData": {
            "createRequest": {
                "requestId": str(uuid.uuid4()),          # unique per event
                "conferenceSolutionKey": {"type": "hangoutsMeet"},
            }
        },
        "reminders": {
            "useDefault": False,
            "overrides": [
                {"method": "email",  "minutes": 1440},  # 24 h
                {"method": "popup",  "minutes": 30},
            ],
        },
    }

    created = (
        service.events()
        .insert(
            calendarId="primary",
            body=event,
            conferenceDataVersion=1,
            sendUpdates="all",
        )
        .execute()
    )

    meet_link = (
        created.get("conferenceData", {})
               .get("entryPoints", [{}])[0]
               .get("uri", "N/A")
    )

    return {
        "event_id":   created["id"],
        "event_link": created["htmlLink"],
        "meet_link":  meet_link,
    }


# ─────────────────────────────────────────────────────────────
# Tool 2 — SMTP Email Sender
# ─────────────────────────────────────────────────────────────
@tool
def send_email_tool(to_email: str, subject: str, html_body: str) -> dict:
    """
    Send an HTML email via Gmail SMTP (TLS).
    Reads SMTP credentials from environment variables.
    """
    msg             = MIMEMultipart("alternative")
    msg["To"]       = to_email
    msg["From"]     = SMTP_USER
    msg["Subject"]  = subject
    msg.attach(MIMEText(html_body, "html"))

    with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
        server.ehlo()
        server.starttls()
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.sendmail(SMTP_USER, to_email, msg.as_string())

    return {"status": "sent", "to": to_email}
def check_candidate_reply(candidate_email):

    service = get_calendar_service()

    gmail = build(
        "gmail",
        "v1",
        credentials=service._http.credentials
    )

    results = gmail.users().messages().list(

        userId="me",

        q=f'is:unread from:{candidate_email}'

    ).execute()

    messages = results.get("messages", [])
    if messages:
        

        messages = [messages[0]]
    print()

    print("Candidate:", candidate_email)

    print("Messages Found")


    for msg in messages:

        msg_data = gmail.users().messages().get(

            userId="me",

            id=msg["id"],

            format="full"

        ).execute()


        headers = msg_data["payload"]["headers"]

        sender = ""


        for h in headers:

            if h["name"]=="From":

                sender=h["value"]


        body=""


        parts=msg_data["payload"].get("parts",[])
        if not parts:
            data = msg_data["payload"]["body"].get("data")
            if data:
                body = base64.urlsafe_b64decode(data).decode()


        for part in parts:

            if part["mimeType"]=="text/plain":

                data=part["body"]["data"]

                body=base64.urlsafe_b64decode(

                    data

                ).decode()

                break


        yield msg["id"], sender, body

def extract_reply_text(body: str) -> str:
    """
    Keep only the candidate's reply and strip common quoted-message blocks.
    Gmail replies often include the original shortlist email, which can contain
    the word "reject" and confuse classification if we scan the full thread.
    """
    text = body.strip()
    split_markers = [
        r"\nOn .+wrote:",
        r"\nFrom:",
        r"\nSent:",
        r"\n-----Original Message-----",
    ]

    cut_at = len(text)
    for marker in split_markers:
        match = re.search(marker, text, flags=re.IGNORECASE | re.DOTALL)
        if match and match.start() < cut_at:
            cut_at = match.start()

    text = text[:cut_at]
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(">"):
            continue
        lines.append(stripped)

    return " ".join(lines)


def classify_reply(body):

    body = extract_reply_text(body).lower()

    accept_match = re.search(r"\baccept(?:ed|s|ing)?\b|\byes\b|\bconfirm(?:ed|ing)?\b", body)
    reject_match = re.search(r"\breject(?:ed|s|ing)?\b|\bdeclin(?:e|ed|ing)?\b|\bnot interested\b|\bunable\b", body)

    if accept_match and not reject_match:
        return "accept"
    if reject_match and not accept_match:
        return "reject"
    if accept_match and reject_match:
        return "accept" if accept_match.start() < reject_match.start() else "reject"

    return "unknown"
# ─────────────────────────────────────────────────────────────
# LangGraph Node 1 — Send Shortlist Email
# ─────────────────────────────────────────────────────────────
def send_shortlist_email_node(state: CandidateState) -> dict:
    """
    Sends a styled HTML shortlist email to the candidate.
    The email asks the candidate to reply with ACCEPT or REJECT.
    """
    cid   = state["candidate_id"]
    name  = state["candidate_name"]
    email = state["candidate_email"]
    date  = state["interview_date"]
    start = state["start_time"]
    end   = state["end_time"]



    html_body = f"""
    <html>
    <body style="font-family:Arial,sans-serif;color:#333;max-width:600px;margin:auto;padding:24px;">

      <h2 style="color:#1a73e8;">🎉 Congratulations, {name}!</h2>

      <p>
        We are pleased to inform you that you have been <strong>shortlisted</strong>
        for an interview with our team.
      </p>

      <table style="border-collapse:collapse;margin:20px 0;width:100%;">
        <tr>
          <td style="padding:8px 16px 8px 0;font-weight:bold;color:#555;">📅 Date</td>
          <td style="padding:8px 0;">{date}</td>
        </tr>
        <tr>
          <td style="padding:8px 16px 8px 0;font-weight:bold;color:#555;">⏰ Time</td>
          <td style="padding:8px 0;">{start} – {end} (IST)</td>
        </tr>
        <tr>
          <td style="padding:8px 16px 8px 0;font-weight:bold;color:#555;">📍 Mode</td>
          <td style="padding:8px 0;">Google Meet (link sent on confirmation)</td>
        </tr>
      </table>

      <p><p>

Please reply to this email with one of the following:

</p>

<ul>

<li>ACCEPT</li>

<li>REJECT</li>

</ul>

<p>

You may also write:

"I accept the offer"

or

"I reject the offer"

</p></p>

      
    


      <hr style="border:none;border-top:1px solid #eee;margin:24px 0;"/>
      <p style="color:#999;font-size:12px;">HR Team · TalentFlow AI</p>

    </body>
    </html>
    """

    result = send_email_tool.invoke({
        "to_email":  email,
        "subject":    f"Interview Invitation | Candidate ID {cid}",
        "html_body": html_body,
    })

    print(f"[Node] send_shortlist_email → {result}")
    return {"email_status": "shortlist_sent"}


# ─────────────────────────────────────────────────────────────
# LangGraph Node 2 — Schedule Calendar Event
# ─────────────────────────────────────────────────────────────
def schedule_calendar_event_node(state: CandidateState) -> dict:
    """
    Calls the Google Calendar tool to create the event + Meet link.
    Updates state with event_id and meet_link.
    """
    print(f"[Node] schedule_calendar_event → {state['candidate_name']}")

    result = schedule_google_calendar_tool.invoke({
        "candidate_name":  state["candidate_name"],
        "candidate_email": state["candidate_email"],
        "hr_email":        state["hr_email"],
        "interview_date":  state["interview_date"],
        "start_time":      state["start_time"],
        "end_time":        state["end_time"],
    })

    print(f"[Node] Calendar event created → {result}")
    return {
        "event_id":  result["event_id"],
        "meet_link": result["meet_link"],
    }


# ─────────────────────────────────────────────────────────────
# LangGraph Node 3 — Send Confirmation Email
# ─────────────────────────────────────────────────────────────
def send_confirmation_email_node(state: CandidateState) -> dict:
    """
    Sends a confirmation email with the Google Meet link to the candidate.
    """
    html_body = f"""
    <html>
    <body style="font-family:Arial,sans-serif;color:#333;max-width:600px;margin:auto;padding:24px;">

      <h2 style="color:#34a853;">Interview Confirmed!</h2>

      <p>Hello <strong>{state['candidate_name']}</strong>,</p>

      <p>
        Your interview has been <strong>scheduled successfully</strong>.
        Here are your details:
      </p>

      <table style="border-collapse:collapse;margin:20px 0;width:100%;">
        <tr>
          <td style="padding:8px 16px 8px 0;font-weight:bold;color:#555;">📅 Date</td>
          <td>{state['interview_date']}</td>
        </tr>
        <tr>
          <td style="padding:8px 16px 8px 0;font-weight:bold;color:#555;">⏰ Time</td>
          <td>{state['start_time']} – {state['end_time']} (IST)</td>
        </tr>
        <tr>
          <td style="padding:8px 16px 8px 0;font-weight:bold;color:#555;">🎥 Google Meet</td>
          <td>
            <a href="{state['meet_link']}" style="color:#1a73e8;">
              {state['meet_link']}
            </a>
          </td>
        </tr>
      </table>

      <p>
        A calendar invite has also been sent to your email.
        Please join 5 minutes early to test your audio and video.
      </p>

      <p>Best of luck! We look forward to speaking with you.</p>

      <hr style="border:none;border-top:1px solid #eee;margin:24px 0;"/>
      <p style="color:#999;font-size:12px;">Regards · HR Team · TalentFlow AI</p>

    </body>
    </html>
    """

    result = send_email_tool.invoke({
        "to_email":  state["candidate_email"],
        "subject":   "Interview Confirmed – Google Meet Link Inside",
        "html_body": html_body,
    })

    print(f"[Node] send_confirmation_email → {result}")
    return {"email_status": "confirmation_sent"}


# ─────────────────────────────────────────────────────────────
# LangGraph Node 4 — Rejected
# ─────────────────────────────────────────────────────────────
def rejected_node(state: CandidateState) -> dict:
    """
    Candidate declined the interview.
    No calendar event is created; we just log the rejection.
    """
    print(f"[Node] rejected → {state['candidate_name']} declined the interview.")
    return {
        "response":     "rejected",
        "email_status": "candidate_rejected",
    }


# ─────────────────────────────────────────────────────────────
# LangGraph Routing
# ─────────────────────────────────────────────────────────────
def route_candidate(
    state: CandidateState,
) -> Literal["schedule_calendar_event", "rejected"]:
    """
    Conditional edge: routes to scheduling if candidate accepted,
    otherwise to the rejected node.
    """
    if state.get("response", "").lower() == "accept":
        return "schedule_calendar_event"
    return "rejected"


# ─────────────────────────────────────────────────────────────
# Build LangGraph
# ─────────────────────────────────────────────────────────────
def build_graph() -> StateGraph:
    """Builds and compiles the LangGraph interview scheduling workflow."""

    builder = StateGraph(CandidateState)

    # Add nodes
    builder.add_node("send_shortlist_email",    send_shortlist_email_node)
    builder.add_node("schedule_calendar_event", schedule_calendar_event_node)
    builder.add_node("send_confirmation_email", send_confirmation_email_node)
    builder.add_node("rejected",                rejected_node)

    # Entry point
    builder.set_entry_point("send_shortlist_email")

    # After shortlist email: graph ends (candidate must click a button to re-invoke)
    builder.add_edge("send_shortlist_email", END)


    builder.add_conditional_edges(
        "receive_response",
        route_candidate,
        {
            "schedule_calendar_event": "schedule_calendar_event",
            "rejected":                "rejected",
        },
    )
    builder.add_node(
        "receive_response",
        lambda state: state,   # passthrough — routing happens in the conditional edge
    )
    builder.add_edge("schedule_calendar_event", "send_confirmation_email")
    builder.add_edge("send_confirmation_email", END)
    builder.add_edge("rejected", END)

    return builder.compile()
def build_shortlist_graph():

    builder = StateGraph(CandidateState)

    builder.add_node(
        "send_shortlist_email",
        send_shortlist_email_node
    )

    builder.set_entry_point(
        "send_shortlist_email"
    )

    builder.add_edge(
        "send_shortlist_email",
        END
    )

    return builder.compile()

shortlist_graph = build_shortlist_graph()








# ─────────────────────────────────────────────────────────────
# Main — Send Shortlist Emails + Start Server
# ─────────────────────────────────────────────────────────────
def send_all_shortlist_emails():
    """
    Runs at startup — invokes the LangGraph shortlist node
    for every candidate in the in-memory DB.
    """

    for candidate_id, candidate in candidates_db.items():
        print(f"→ Sending shortlist email to {candidate['candidate_name']} ({candidate['candidate_email']})...")

        mm: CandidateState = {
            **candidate,
            "response":     "",
            "event_id":     "",
            "meet_link":    "",
            "email_status": "",
        }

        result = shortlist_graph.invoke(mm)
        candidates_db[candidate_id]["email_status"] = result.get("email_status", "")
        print(f" Done: {result.get('email_status')}\n")

    print("All shortlist emails sent. Analyzing replies...\n")




def process_candidate_replies():

    for candidate in candidates_db.values():
        if candidate["status"]!="pending":
            continue

        candidate_email = candidate["candidate_email"]


        for msg_id,sender,body in check_candidate_reply(
           candidate_email):
            

            response = classify_reply(body)

            print(sender)

            print(response)


            state = {

                **candidate,

                "response": response

            }


            if response=="accept":

                result = schedule_calendar_event_node(

                    state

                )

                state.update(result)

                send_confirmation_email_node(state)
               
                candidate["status"]="scheduled"
                print(f"{candidate['candidate_name']} scheduled.")


            elif response=="reject":
            
                rejected_node(state)
                candidate["status"]="rejected"
                print(f"{candidate['candidate_name']} rejected.")
                
            else:
                print("Print Unknown Response")
               

if __name__ == "__main__":
    if not candidates_db:
        raise SystemExit("No candidates configured. Copy candidates.example.json to candidates.local.json and enter authorized test records.")
    if not SMTP_USER or not SMTP_PASSWORD:
        raise SystemExit("Set SMTP_USER and SMTP_PASSWORD in your local .env first.")
    send_all_shortlist_emails()
    while True:
        

        process_candidate_replies()
        time.sleep(30)
