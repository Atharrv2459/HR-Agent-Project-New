# HR Recruitment Agent

A Python-based recruitment workflow prototype with agentic job-description generation, human-in-the-loop approval, keyword-based resume scoring and automated interview coordination. The repository contains three standalone modules that demonstrate different stages of recruitment; it is not a fully integrated production HR platform.

## Features

| Module | Implemented capabilities |
| --- | --- |
| Job description generation | Streamlit form, LangGraph workflow, Hugging Face Llama 3.1 8B Instruct generation, template-based demo fallback, HR approval/rejection/regeneration, in-session job board and SMTP notification |
| Resume scoring | Desktop Tkinter interface, PDF and DOCX text extraction, keyword extraction and whole-word/phrase matching against a job description, ATS-style keyword match score |
| Interview scheduling | LangGraph shortlist email workflow, Gmail reply polling, accept/reject classification, Google Calendar event creation with Google Meet, confirmation and rejection emails |

## Workflow

```mermaid
flowchart TD
    A[HR enters job requirements] --> B[Generate JD]
    B --> C{HR review}
    C -->|Regenerate| B
    C -->|Reject| D[Stop]
    C -->|Approve| E[Local job board and HR notification]
    F[Resume and JD] --> G[Keyword-based ATS scoring]
    H[Local candidate configuration] --> I[Send shortlist email]
    I --> J[Poll Gmail replies]
    J -->|Accept| K[Create calendar event and Meet link]
    K --> L[Send confirmation]
    J -->|Reject| M[Send rejection acknowledgement]
```

The three branches above run independently. Candidate data is configured locally for scheduling; automated transfer from the resume scorer to the scheduler is not implemented in this snapshot.

## Technology stack

- Python, Streamlit and Tkinter
- LangGraph and LangChain
- Hugging Face inference (Llama 3.1 8B Instruct)
- PDFPlumber, python-docx and scikit-learn
- Google Calendar API, Gmail API, Google OAuth and SMTP
- python-dotenv for local configuration
- OpenAI SDK for an optional API connectivity test

## Project structure

```text
HR-Agent-Project/
├── .gitignore
├── README.md
├── JD generation phase/
│   ├── .env.example
│   ├── jd_generation_main.py
│   ├── jd_variant_1.py
│   ├── jd_variant_3.py
│   ├── parsing.py
│   ├── parsing_streamlit.py
│   ├── test_openai.py
│   ├── mail.py
│   └── requirements.txt
└── Calendar scheduling/
    ├── .env.example
    ├── calendar_main.py
    ├── candidates.example.json
    └── requirements.txt
```

`jd_generation_main.py` is the primary JD interface. The two variants are earlier experimental interfaces. Despite its filename, `parsing_streamlit.py` is another Tkinter desktop scorer. `mail.py` is an empty original placeholder.

## Getting started

Use a recent Python version supported by the listed dependencies (Python 3.11 is a reasonable starting point). Open a terminal in the extracted project folder.

### 1. JD generation

Windows PowerShell:

```powershell
cd "JD generation phase"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run jd_generation_main.py
```

On macOS/Linux, activate with `source .venv/bin/activate` and copy the example with `cp .env.example .env`.

Edit the local `.env` before using external integrations:

| Variable | Purpose |
| --- | --- |
| HUGGINGFACEHUB_API_TOKEN | Optional Hugging Face token; blank uses demo JD template |
| SMTP_HOST / SMTP_PORT | SMTP server and port |
| SMTP_USER / SMTP_PASSWORD | Local SMTP credentials for approval notification |
| OPENAI_API_KEY | Optional; used by the separate OpenAI connectivity test |

The live model requires suitable Hugging Face model/inference access. Review any generated or template JD before approval. Without configured SMTP, email notification may fail even if the JD appears on the local job board.

### 2. Resume scoring

From the same phase directory and environment, run:

```bash
python parsing.py
```

Select a local PDF or DOCX resume, paste a job description and calculate its keyword-based match score. Tkinter requires a graphical desktop and may need a system package on Linux. Use synthetic resumes for demonstrations. This score is a simple screening aid, not a validated assessment of candidate suitability.

The optional OpenAI connectivity test sends a small request to OpenAI; configure your own key and run `python test_openai.py` only if desired. It is not required by the JD generation or resume scoring workflows.

### 3. Interview scheduling

Open a separate terminal at the project root:

```powershell
cd "Calendar scheduling"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
Copy-Item candidates.example.json candidates.local.json
```

- Configure SMTP in your private `.env`.
- In your own Google Cloud project, enable Google Calendar API and Gmail API. Configure OAuth consent and a desktop OAuth client, then save the downloaded client configuration as `credentials.json` in this directory.
- Replace the fictional candidate record in `candidates.local.json` with authorized test accounts and a future interview date and time. The scheduler assumes Asia/Kolkata time.
- Keep the local candidate file, OAuth configuration, cached token and SMTP credentials out of version control.
- Start the scheduler:

```bash
python calendar_main.py
```

The scheduler sends shortlist emails immediately on startup and then polls Gmail every 30 seconds. On first authorized use, Google OAuth may open a browser and create a local `token.pickle`. Only use a token cache created by your own run; never load one from an untrusted source. Reply to a shortlist message with ACCEPT or REJECT. An accepted reply triggers calendar scheduling and a confirmation email. Stop with Ctrl+C.

## Current limitations

- The job board and scheduling state are in memory; data is not persisted across restarts.
- External job-board publishing functions are commented-out prototypes. LinkedIn publishing is not implemented.
- The scheduler is a standalone polling script, not a running FastAPI service in this version. There is no integrated database, login, or automated candidate intake in the supplied source.
- The reply classifier is keyword-based and needs review for ambiguous responses; scheduling state is not durable, so reruns can resend emails or recreate events.
- LLM generation, SMTP, OAuth and calendar operations need valid local accounts and network access. These integrations were not invoked during repository cleanup.

## Security and privacy

Never commit real credentials, authentication caches, resumes or candidate lists. Copy the provided examples into ignored local files, use your own credentials, and review staged files before pushing. Rotate any previously exposed API keys, SMTP passwords or Google OAuth credentials and revoke associated OAuth tokens. Ensure you have permission to publish the project and use all data or integrations involved.
