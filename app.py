from __future__ import annotations

import tempfile
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from smartnode_triage import (
    SUPPORTED_AUDIO_VIDEO_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_TEXT_EXTENSIONS,
    TriageResult,
    classify_audio_file,
    classify_transcript,
    read_text_file,
)


st.set_page_config(
    page_title="SmartNode Support AI Triage",
    page_icon="SN",
    layout="wide",
)


CATEGORY_COLORS = {
    "Closed": "#16a34a",
    "Open": "#2563eb",
    "Urgent": "#dc2626",
}

LANGUAGE_OPTIONS = {
    "Auto detect": None,
    "English": "en",
    "Hindi": "hi",
    "Gujarati": "gu",
    "Marathi": "mr",
    "Tamil": "ta",
    "Telugu": "te",
    "Bengali": "bn",
    "Punjabi": "pa",
    "Urdu": "ur",
}

SAMPLE_EMPLOYEES = [
    {
        "name": "Aarav Shah",
        "role": "Customer Support Lead",
        "team": "Support",
        "email": "aarav.shah@smartnode.local",
    },
    {
        "name": "Neha Patel",
        "role": "Service Coordinator",
        "team": "Service",
        "email": "neha.patel@smartnode.local",
    },
    {
        "name": "Rohan Mehta",
        "role": "Field Technician",
        "team": "Field Service",
        "email": "rohan.mehta@smartnode.local",
    },
    {
        "name": "Priya Desai",
        "role": "Dealer Support Specialist",
        "team": "Dealer Support",
        "email": "priya.desai@smartnode.local",
    },
    {
        "name": "Kunal Joshi",
        "role": "Cloud/App Engineer",
        "team": "Engineering",
        "email": "kunal.joshi@smartnode.local",
    },
]

PRIORITY_BY_CATEGORY = {
    "Closed": "Low",
    "Open": "Medium",
    "Urgent": "Critical",
}

SLA_HOURS_BY_CATEGORY = {
    "Closed": 0,
    "Open": 24,
    "Urgent": 2,
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1220px;
        }
        .sn-hero {
            border: 1px solid #d7d3c7;
            background: linear-gradient(135deg, #f7f5ef 0%, #ffffff 52%, #e8f5f2 100%);
            padding: 22px 24px;
            border-radius: 8px;
            margin-bottom: 18px;
        }
        .sn-logo {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            font-weight: 800;
            font-size: 22px;
            letter-spacing: 0;
            color: #0f172a;
        }
        .sn-mark {
            width: 34px;
            height: 34px;
            border-radius: 7px;
            background: #0f766e;
            color: white;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 14px;
            font-weight: 800;
        }
        .sn-subtitle {
            color: #475569;
            font-size: 15px;
            margin-top: 6px;
        }
        .metric-card {
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 14px 16px;
            background: white;
            min-height: 118px;
        }
        .metric-label {
            color: #64748b;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0;
            margin-bottom: 6px;
        }
        .metric-value {
            font-size: 26px;
            line-height: 1.1;
            font-weight: 800;
            color: #111827;
        }
        .urgent { color: #dc2626; }
        .open { color: #2563eb; }
        .closed { color: #16a34a; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    if "results" not in st.session_state:
        st.session_state.results = []
    if "tickets" not in st.session_state:
        st.session_state.tickets = []
    if "ticket_seq" not in st.session_state:
        st.session_state.ticket_seq = 1000


def result_to_row(result: TriageResult) -> dict:
    row = asdict(result)
    row["confidence_percent"] = round(result.confidence * 100, 1)
    return row


def save_uploaded_file(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp.write(uploaded_file.getbuffer())
    temp.flush()
    temp.close()
    return Path(temp.name)


def add_result(result: TriageResult) -> None:
    st.session_state.results.insert(0, result_to_row(result))


def create_ticket(result: pd.Series, assignee: dict, priority: str, sla_hours: int, notes: str) -> dict:
    st.session_state.ticket_seq += 1
    now = datetime.now()
    due_at = None if sla_hours == 0 else now + timedelta(hours=sla_hours)
    status = "Closed" if result["category"] == "Closed" else "New"
    ticket = {
        "ticket_id": f"SN-{st.session_state.ticket_seq}",
        "created_at": now.strftime("%Y-%m-%d %H:%M"),
        "due_at": due_at.strftime("%Y-%m-%d %H:%M") if due_at else "No SLA required",
        "status": status,
        "priority": priority,
        "category": result["category"],
        "confidence": f'{float(result["confidence"]) * 100:.1f}%',
        "assignee": assignee["name"],
        "team": assignee["team"],
        "assignee_email": assignee["email"],
        "source": result["source_name"],
        "summary": result["summary"],
        "next_action": result["next_action"],
        "notes": notes.strip() or "Created from AI triage result.",
    }
    st.session_state.tickets.insert(0, ticket)
    return ticket


def render_header() -> None:
    st.markdown(
        """
        <div class="sn-hero">
            <div class="sn-logo"><span class="sn-mark">SN</span><span>SmartNode Support AI Triage</span></div>
            <div class="sn-subtitle">
                Operational workflow for transcribing customer/dealer communication, classifying priority, and creating follow-up tickets.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_manual_text_section() -> None:
    st.subheader("Customer Mail / Message / Notes")
    text = st.text_area(
        "Paste customer email, WhatsApp message, dealer portal note, or call transcript",
        height=170,
        placeholder="Customer reports burning smell near touch panel and switch is heating. Needs immediate callback.",
    )
    uploaded_text = st.file_uploader(
        "Or upload a text/message file",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_TEXT_EXTENSIONS)],
        key="text_upload",
    )

    col_a, col_b = st.columns([1, 3])
    with col_a:
        analyze = st.button("Analyze Text", type="primary", use_container_width=True)
    with col_b:
        st.caption("Supported text/message files: TXT, EML, MD, CSV, LOG.")

    if not analyze:
        return

    try:
        final_text = text.strip()
        source_name = "manual_input"
        if uploaded_text is not None:
            path = save_uploaded_file(uploaded_text)
            final_text = read_text_file(path)
            source_name = uploaded_text.name
        result = classify_transcript(final_text, source_type="message", source_name=source_name)
        add_result(result)
        st.success("Message classified successfully.")
    except Exception as exc:
        st.error(str(exc))


def render_audio_section() -> None:
    st.subheader("Audio / Video Call Recording")
    uploaded_media = st.file_uploader(
        "Upload phone recording or video call file",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_AUDIO_VIDEO_EXTENSIONS)],
        key="media_upload",
    )

    col_1, col_2, col_3 = st.columns(3)
    with col_1:
        model_size = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=1)
    with col_2:
        language_label = st.selectbox("Spoken language", list(LANGUAGE_OPTIONS), index=0)
    with col_3:
        task = st.selectbox(
            "Speech task",
            ["translate", "transcribe"],
            index=0,
            help="Use translate for Hindi/Gujarati/code-mixed calls because the current triage classifier is English-based.",
        )

    analyze = st.button("Transcribe And Analyze", type="primary", use_container_width=True)
    st.caption("Audio/video support depends on ffmpeg. Phone .m4a recordings, MP3, WAV, MP4, MOV, WEBM, and similar formats are supported.")

    if not analyze:
        return
    if uploaded_media is None:
        st.warning("Upload an audio or video file first.")
        return

    try:
        path = save_uploaded_file(uploaded_media)
        with st.spinner("Transcribing and classifying. This can take a minute on CPU..."):
            result = classify_audio_file(
                path,
                model_size=model_size,
                language=LANGUAGE_OPTIONS[language_label],
                task=task,
            )
        add_result(result)
        st.success("Audio/video classified successfully.")
    except Exception as exc:
        st.error(str(exc))


def render_image_section() -> None:
    st.subheader("Image Attachment")
    uploaded_image = st.file_uploader(
        "Upload screenshot/photo attachment",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_IMAGE_EXTENSIONS)],
        key="image_upload",
    )
    if uploaded_image is not None:
        st.image(uploaded_image, caption=uploaded_image.name, use_container_width=True)
        st.info(
            "Image OCR/vision extraction is not enabled in the current release. "
            "If the attachment contains customer text, paste that text in the message section for classification."
        )


def render_result_cards(df: pd.DataFrame) -> None:
    latest = df.iloc[0]
    category = latest["category"]
    confidence = float(latest["confidence"])
    category_class = category.lower()

    col_1, col_2, col_3 = st.columns(3)
    with col_1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Output Category</div>
                <div class="metric-value {category_class}">{category}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Confidence Score</div>
                <div class="metric-value">{confidence * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(confidence, 0.0), 1.0))
    with col_3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Source</div>
                <div class="metric-value" style="font-size: 18px;">{latest["source_type"]}</div>
                <div style="color:#64748b;font-size:12px;margin-top:6px;">{latest["source_name"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Summary / Outcome")
    st.write(latest["summary"])
    st.markdown("#### Recommended Action")
    st.success(latest["next_action"])

    with st.expander("View extracted text / transcript", expanded=False):
        st.write(latest["transcript"])

    render_ticket_action_panel(latest)


def render_ticket_action_panel(latest: pd.Series) -> None:
    st.markdown("#### Action Workflow")
    category = latest["category"]
    default_priority = PRIORITY_BY_CATEGORY[category]
    default_sla = SLA_HOURS_BY_CATEGORY[category]

    if category == "Closed":
        st.info("This item is marked Closed. You can still create a closure record, but no follow-up SLA is required.")
    elif category == "Urgent":
        st.warning("Urgent case detected. Create a high-priority ticket and assign it to support/service immediately.")
    else:
        st.info("Open case detected. Create a follow-up ticket, assign an owner, and set an SLA reminder.")

    employee_labels = [
        f'{emp["name"]} - {emp["role"]} ({emp["team"]})'
        for emp in SAMPLE_EMPLOYEES
    ]
    default_employee_index = 1
    if category == "Urgent":
        default_employee_index = 0
    elif "dealer" in str(latest["transcript"]).lower():
        default_employee_index = 3

    with st.form("create_ticket_form", clear_on_submit=False):
        col_1, col_2 = st.columns(2)
        with col_1:
            selected_employee = st.selectbox(
                "Assign owner",
                employee_labels,
                index=default_employee_index,
            )
            priority = st.selectbox(
                "Priority",
                ["Low", "Medium", "High", "Critical"],
                index=["Low", "Medium", "High", "Critical"].index(default_priority),
            )
        with col_2:
            sla_hours = st.number_input(
                "SLA reminder in hours",
                min_value=0,
                max_value=168,
                value=default_sla,
                step=1,
                help="0 means no follow-up SLA required.",
            )
            status_preview = "Closed" if category == "Closed" else "New"
            st.text_input("Initial status", value=status_preview, disabled=True)

        notes = st.text_area(
            "Ticket notes",
            value=latest["next_action"],
            height=90,
        )
        submitted = st.form_submit_button(
            "Create Follow-Up Ticket",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        assignee = SAMPLE_EMPLOYEES[employee_labels.index(selected_employee)]
        ticket = create_ticket(latest, assignee, priority, int(sla_hours), notes)
        st.success(
            f'Ticket {ticket["ticket_id"]} created and assigned to {ticket["assignee"]}. '
            f'SLA due: {ticket["due_at"]}.'
        )


def render_charts(df: pd.DataFrame) -> None:
    st.markdown("#### Category Distribution")
    count_df = (
        df.groupby("category")
        .size()
        .reindex(["Closed", "Open", "Urgent"], fill_value=0)
        .reset_index(name="count")
    )
    st.bar_chart(count_df, x="category", y="count", color="#0f766e", use_container_width=True)

    st.markdown("#### Confidence By Request")
    confidence_df = df[["source_name", "category", "confidence_percent"]].copy()
    confidence_df["request"] = [f"#{len(confidence_df) - i}" for i in range(len(confidence_df))]
    st.line_chart(confidence_df, x="request", y="confidence_percent", color="#2563eb", use_container_width=True)


def render_results_section() -> None:
    st.subheader("Classification Model Response")
    if not st.session_state.results:
        st.info("Upload an audio/video file or analyze a message to see results here.")
        render_ticket_table()
        return

    df = pd.DataFrame(st.session_state.results)
    render_result_cards(df)
    render_charts(df)
    st.markdown("#### Analysis History")
    st.dataframe(
        df[["source_type", "source_name", "category", "confidence_percent", "summary", "next_action"]],
        use_container_width=True,
        hide_index=True,
    )

    if st.button("Clear History", use_container_width=True):
        st.session_state.results = []
        st.rerun()

    render_ticket_table()


def render_ticket_table() -> None:
    st.markdown("#### Created Tickets")
    if not st.session_state.tickets:
        st.caption("No tickets created yet.")
        return

    ticket_df = pd.DataFrame(st.session_state.tickets)
    st.dataframe(
        ticket_df[
            [
                "ticket_id",
                "status",
                "priority",
                "category",
                "assignee",
                "team",
                "due_at",
                "summary",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    csv = ticket_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Tickets CSV",
        data=csv,
        file_name="smartnode_triage_tickets.csv",
        mime="text/csv",
        use_container_width=True,
    )


def main() -> None:
    inject_css()
    init_state()
    render_header()

    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        render_audio_section()
        st.divider()
        render_manual_text_section()
        st.divider()
        render_image_section()
    with right:
        render_results_section()


if __name__ == "__main__":
    main()
