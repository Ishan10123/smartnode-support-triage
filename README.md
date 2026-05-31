# SmartNode Support Intelligence

## Overview

SmartNode Support Intelligence is a local AI-assisted support triage application for customer and dealer communications. It accepts call recordings, video/audio files, email/message text, and customer attachments, then produces a support category, confidence score, summary, recommended action, and ticket assignment workflow.

## Components

- `app.py`: Streamlit application for the live operational workflow.
- `smartnode_triage.py`: reusable classification, transcription, summary, and action logic.
- `SmartNode_Support_Triage_Notebook.ipynb`: notebook validation workflow using the same backend logic.
- `SmartNode_Support_Intelligence_Use_Cases.pptx`: one-slide use-case and benefits presentation.
- `build_artifacts.py`: utility to regenerate the README, notebook, and presentation.
- `requirements.txt`: Python dependencies.

## Capabilities

- Audio/video upload with Whisper transcription or translation.
- Multilingual call support for English, Hindi, Gujarati, and other Whisper-supported languages.
- Text/message classification for emails, WhatsApp notes, dealer portal notes, and call transcripts.
- `Closed`, `Open`, and `Urgent` triage categories.
- Confidence score, issue summary, and recommended support action.
- Ticket creation with assignee, priority, SLA reminder, and CSV export.
- Category distribution and confidence trend charts.

## Setup

```powershell
cd D:\Smartnode_DS_Project
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install ffmpeg for audio/video transcription:

```powershell
winget install Gyan.FFmpeg
```

Restart VS Code or the terminal after installing ffmpeg.

## Run the Application

```powershell
python -m streamlit run app.py
```

## Run the Notebook

Open `SmartNode_Support_Triage_Notebook.ipynb` in VS Code or Jupyter and use the `.venv` interpreter.

## Operating Assumptions

- No private SmartNode call recordings, support tickets, CRM data, or labeled issue history were provided.
- The bundled reference dataset is domain-specific and intended to demonstrate the workflow. A production model should be trained and validated on historical SmartNode support data.
- Urgent cases are intentionally prioritized because missed safety or escalation events are more costly than over-escalation.
- Image attachments are accepted and previewed. OCR/vision extraction is not enabled in the current release.

## Production Integration Path

- Connect support mailboxes through Gmail, Microsoft 365, or helpdesk APIs.
- Connect call recordings from the call center or telephony platform.
- Connect WhatsApp Business API, dealer portal, CRM, and ERP sources.
- Map customer IDs, dealer IDs, phone numbers, email addresses, product SKUs, installation sites, and warranty status.
- Create tickets in Zoho Desk, Freshdesk, Salesforce, HubSpot, or an internal SmartNode support portal.
- Add PII masking, audit logs, access control, retention policies, and human review for low-confidence cases.
- Monitor urgent precision/recall, SLA compliance, reopen rate, repeat-contact rate, and CSAT/NPS.

## Public Context Referenced

- [SmartNode LinkedIn public company profile](https://www.linkedin.com/company/smartnode/)
- [SmartNode public website](https://smartnode.in)
- [ExportersIndia SmartNode public listing](https://www.exportersindia.com/smartnode/)
