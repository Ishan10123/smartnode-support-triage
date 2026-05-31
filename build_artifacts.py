from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PRESENTATION_PATH = ROOT / "SmartNode_Support_Intelligence_Use_Cases.pptx"
NOTEBOOK_PATH = ROOT / "SmartNode_Support_Triage_Notebook.ipynb"
README_PATH = ROOT / "README.md"


def create_presentation() -> Path:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def rgb(value: str) -> RGBColor:
        value = value.strip("#")
        return RGBColor(int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))

    def shape_box(x: float, y: float, w: float, h: float, fill: str, line: str | None = None, rounded: bool = False):
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
            Inches(x),
            Inches(y),
            Inches(w),
            Inches(h),
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
        shape.line.color.rgb = rgb(line or fill)
        shape.line.width = Pt(0.75)
        return shape

    def text_box(x: float, y: float, w: float, h: float, runs, fill: str | None = None, line: str | None = None, rounded: bool = False):
        shape = shape_box(x, y, w, h, fill, line, rounded) if fill else slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = shape.text_frame
        frame.clear()
        frame.margin_left = Inches(0.12)
        frame.margin_right = Inches(0.12)
        frame.margin_top = Inches(0.08)
        frame.margin_bottom = Inches(0.08)
        frame.vertical_anchor = MSO_ANCHOR.TOP
        for idx, (text, size, color, bold) in enumerate(runs):
            paragraph = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
            paragraph.space_after = Pt(4)
            run = paragraph.add_run()
            run.text = text
            run.font.name = "Aptos"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = rgb(color)

    shape_box(0, 0, 13.333, 7.5, "F7F5EF")
    shape_box(0, 0, 13.333, 0.16, "0F766E")
    text_box(0.42, 0.32, 8.55, 0.78, [
        ("SmartNode customer support intelligence workflow", 25, "111827", True),
        ("Speech-to-text, message triage, ticket assignment, SLA tracking, and management visibility", 10.5, "475569", False),
    ])
    text_box(9.72, 0.3, 2.92, 0.78, [
        ("Operating Assumption", 8.5, "0F766E", True),
        ("Inputs include customer calls, dealer requests, app/device issues, warranty queries, and service coordination notes.", 8.3, "334155", False),
    ], "FFFFFF", "D7D3C7", True)

    cards = [
        ("AI call and message triage", "Transcribe recordings, classify Closed/Open/Urgent, summarize the issue, and recommend action.", "Reduces manual tagging and improves response consistency."),
        ("Ticket assignment workflow", "Create support tickets with owner, priority, SLA due time, source, summary, and next action.", "Turns model output into an operational queue."),
        ("Dealer support assistant", "Search product FAQs, installation SOPs, warranty terms, and wiring guidance.", "Improves dealer self-service and reduces repeat calls."),
        ("Service risk analytics", "Use ticket history, app logs, IoT heartbeat data, and repeat complaints to flag risk.", "Enables proactive service and fewer escalations."),
    ]
    for idx, (title, description, benefit) in enumerate(cards):
        text_box(0.45 + idx * 3.1, 1.42, 2.78, 1.78, [
            (title, 12.8, "0F172A", True),
            (description, 8.7, "334155", False),
            (f"Expected benefit: {benefit}", 8.1, "0F766E", True),
        ], "FFFFFF", "D7D3C7", True)

    text_box(0.45, 3.58, 12.08, 1.36, [
        ("Live workflow implemented in the application", 15.2, "111827", True),
        ("Audio/video or message input -> Whisper transcription/translation -> urgency rules + Naive Bayes classifier -> category, confidence, summary, next action -> ticket creation and SLA reminder", 10.7, "334155", False),
        ("Current categories: Closed = resolved/no follow-up; Open = follow-up required; Urgent = safety risk, outage, repeated failure, customer escalation, dealer escalation, or SLA risk.", 9.1, "475569", False),
    ], "E8F5F2", "9CCBC3", True)

    text_box(0.45, 5.72, 5.4, 0.82, [
        ("Success metrics", 12, "111827", True),
        ("First-response SLA, urgent recall time, reopen rate, repeat-contact rate, average handling time, CSAT/NPS.", 8.5, "334155", False),
    ], "FFFFFF", "D7D3C7", True)
    text_box(6.15, 5.72, 6.38, 0.82, [
        ("Production path", 12, "111827", True),
        ("Connect mailbox, phone recordings, WhatsApp Business API, dealer portal, CRM/helpdesk, and labeled SmartNode support history.", 8.5, "334155", False),
    ], "FFFFFF", "D7D3C7", True)

    prs.save(PRESENTATION_PATH)
    return PRESENTATION_PATH


def create_notebook() -> Path:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# SmartNode Support Triage Notebook\n",
                "\n",
                "This notebook validates the same backend used by the Streamlit application. It classifies SmartNode customer/dealer communications into `Closed`, `Open`, or `Urgent`, and can transcribe multilingual call recordings through Whisper.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Run only when dependencies are missing.\n",
                "# !pip -q install -r requirements.txt\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "from smartnode_triage import TRAINING_ROWS, classify_audio_file, classify_transcript\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Category Definitions\n",
                "\n",
                "- `Closed`: issue is resolved, informational, or does not require follow-up.\n",
                "- `Open`: follow-up is required, but there is no immediate safety, outage, or escalation signal.\n",
                "- `Urgent`: safety risk, outage, repeat failure, customer/dealer escalation, missed SLA risk, or immediate business impact.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "sample_requests = [\n",
                "    'Customer reports burning smell near touch panel and switch is heating. Immediate support required.',\n",
                "    'Customer changed WiFi router and two smart switches are offline. Technician visit required tomorrow.',\n",
                "    'Agent guided Google Home setup and customer confirmed all lights are working now.',\n",
                "]\n",
                "\n",
                "results = [classify_transcript(text).__dict__ for text in sample_requests]\n",
                "pd.DataFrame(results)[['category', 'confidence', 'summary', 'next_action']]\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Audio/Video Transcription\n",
                "\n",
                "Install ffmpeg before testing phone recordings. For Hindi/Gujarati/code-mixed audio, keep `task='translate'` so Whisper converts the speech to English before classification.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Example usage after uploading a recording:\n",
                "# result = classify_audio_file('customer_call.m4a', model_size='base', language='hi', task='translate')\n",
                "# result\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Production Readiness Notes\n",
                "\n",
                "The current model is an explainable reference implementation using a compact domain dataset. A production deployment should train and validate on historical SmartNode calls/tickets, apply PII masking, calibrate confidence scores, and integrate with CRM/helpdesk and SLA workflows.\n",
            ],
        },
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return NOTEBOOK_PATH


def create_readme() -> Path:
    README_PATH.write_text(
        """# SmartNode Support Intelligence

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
cd D:\\Smartnode_DS_Project
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\\.venv\\Scripts\\Activate.ps1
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
""",
        encoding="utf-8",
    )
    return README_PATH


def main() -> None:
    for path in (create_presentation(), create_notebook(), create_readme()):
        print(path)


if __name__ == "__main__":
    main()
