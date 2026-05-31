from __future__ import annotations

import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


SUPPORTED_AUDIO_VIDEO_EXTENSIONS = {
    ".aac",
    ".aiff",
    ".amr",
    ".avi",
    ".flac",
    ".m4a",
    ".mkv",
    ".mov",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
    ".wma",
}

SUPPORTED_TEXT_EXTENSIONS = {".txt", ".eml", ".md", ".csv", ".log"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
SUPPORTED_WHISPER_TASKS = {"transcribe", "translate"}


TRAINING_ROWS = [
    ("Closed", "Customer called about pairing the SmartNode app with Alexa. Agent guided steps and customer confirmed voice control is working now."),
    ("Closed", "Dealer asked for the latest touch switch brochure and price list. Information was shared on WhatsApp, no technical issue pending."),
    ("Closed", "Customer reported curtain module delay. After reset and calibration the curtain is operating correctly and customer confirmed closure."),
    ("Closed", "User wanted warranty period for WiFi switch panel. Warranty details explained and no service visit required."),
    ("Closed", "Installer asked how to rename rooms in the mobile app. Steps explained and installer confirmed all rooms are renamed."),
    ("Closed", "Customer had a query about Google Home linking. Link completed during the call and all lights are responding."),
    ("Closed", "Dealer asked whether 4 module plate supports fan speed control. Product compatibility answered, no callback needed."),
    ("Closed", "Customer wanted invoice copy for AMC renewal. Email sent and customer acknowledged receipt."),
    ("Open", "Customer says two smart switches are offline after router change. Needs technician visit tomorrow to reconfigure WiFi."),
    ("Open", "Dealer reported app login issue for a customer. Cloud team needs to check account mapping and call back."),
    ("Open", "New bungalow installation has pending scene configuration for living room and master bedroom. Schedule follow-up with installer."),
    ("Open", "Customer wants replacement remote for automation system. Need to verify stock and share payment link."),
    ("Open", "AC control is not taking temperature commands from app. Logs requested and firmware version needs validation."),
    ("Open", "Builder asked for KNX panel quote for sample flat. Sales engineer should prepare BOM and call back."),
    ("Open", "Customer reports app notifications not coming for security sensor. Needs backend check, not blocking home operation."),
    ("Open", "Dealer has five pending installation training questions. Product specialist callback requested this week."),
    ("Urgent", "Customer says main bedroom lights and fan are not turning off and family cannot sleep. Needs immediate technician callback."),
    ("Urgent", "Dealer escalation: premium villa customer angry because full automation stopped after firmware update. Site visit required today."),
    ("Urgent", "Customer reports burning smell near touch panel and switch is heating. Ask to turn off MCB and dispatch service immediately."),
    ("Urgent", "Hotel client says multiple rooms lost lighting control during guest check-in. Operations are impacted, urgent support needed."),
    ("Urgent", "Repeated complaint, fourth call this week, curtain and AC modules still failing after previous technician visit."),
    ("Urgent", "Dealer says builder handover is today and automation demo is failing. Management escalation requested."),
    ("Urgent", "Customer reports security sensor alarm issue at night and wants immediate assistance."),
    ("Urgent", "Customer says no response for three days and will cancel order unless senior support calls within one hour."),
]


URGENT_PATTERNS = [
    r"\burgent\b",
    r"\bimmediate\b",
    r"\btoday\b",
    r"\bone hour\b",
    r"\bescalation\b",
    r"\bangry\b",
    r"\bcancel\b",
    r"\bburning\b",
    r"\bheating\b",
    r"\bsmell\b",
    r"\bmcb\b",
    r"\bnot turning off\b",
    r"\bstopped\b",
    r"\bfourth call\b",
    r"\bthree days\b",
    r"\bguest\b",
]

CLOSED_PATTERNS = [
    r"\bconfirmed\b",
    r"\bworking now\b",
    r"\bresolved\b",
    r"\bno callback\b",
    r"\bno service visit\b",
    r"\backnowledged\b",
    r"\bcompleted\b",
    r"\bno follow up\b",
]


@dataclass(frozen=True)
class TriageResult:
    category: str
    confidence: float
    summary: str
    next_action: str
    transcript: str
    source_type: str = "text"
    source_name: str = "manual_input"


class TextNaiveBayes:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.labels: List[str] = []
        self.class_doc_counts: Counter[str] = Counter()
        self.token_counts: Dict[str, Counter[str]] = defaultdict(Counter)
        self.total_tokens: Counter[str] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "TextNaiveBayes":
        for text, label in zip(texts, labels):
            self.class_doc_counts[label] += 1
            for token in tokenize(text):
                self.token_counts[label][token] += 1
                self.total_tokens[label] += 1
                self.vocabulary.add(token)
        self.labels = sorted(self.class_doc_counts)
        return self

    def predict_proba_one(self, text: str) -> Dict[str, float]:
        if not self.labels:
            raise RuntimeError("Model is not trained.")

        doc_count = sum(self.class_doc_counts.values())
        vocab_size = max(len(self.vocabulary), 1)
        scores: Dict[str, float] = {}

        for label in self.labels:
            prior = math.log(self.class_doc_counts[label] / doc_count)
            denom = self.total_tokens[label] + self.alpha * vocab_size
            score = prior
            for token in tokenize(text):
                count = self.token_counts[label][token]
                score += math.log((count + self.alpha) / denom)
            scores[label] = score

        max_score = max(scores.values())
        exp_scores = {label: math.exp(score - max_score) for label, score in scores.items()}
        total = sum(exp_scores.values())
        return {label: value / total for label, value in exp_scores.items()}

    def predict_one(self, text: str) -> str:
        probabilities = self.predict_proba_one(text)
        return max(probabilities, key=probabilities.get)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text)


def tokenize(text: str) -> List[str]:
    tokens = normalize_text(text).split()
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def rule_override(text: str) -> Optional[str]:
    cleaned = normalize_text(text)
    if any(re.search(pattern, cleaned) for pattern in URGENT_PATTERNS):
        return "Urgent"
    if any(re.search(pattern, cleaned) for pattern in CLOSED_PATTERNS):
        return "Closed"
    return None


def summarize_issue(text: str, max_words: int = 32) -> str:
    words = normalize_text(text).split()
    return " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")


def next_action_for(category: str) -> str:
    return {
        "Closed": "Log resolution, send closure confirmation, and no further escalation is required.",
        "Open": "Create a follow-up ticket, assign an owner, and set an SLA reminder for callback/service visit.",
        "Urgent": "Escalate to senior support/service lead, trigger immediate callback, and prioritize technician dispatch if needed.",
    }[category]


def build_model() -> TextNaiveBayes:
    labels = [label for label, _ in TRAINING_ROWS]
    transcripts = [transcript for _, transcript in TRAINING_ROWS]
    return TextNaiveBayes(alpha=0.8).fit(transcripts, labels)


MODEL = build_model()


def classify_transcript(
    transcript: str,
    *,
    source_type: str = "text",
    source_name: str = "manual_input",
) -> TriageResult:
    if not transcript or not transcript.strip():
        raise ValueError("Transcript/message cannot be empty.")

    override = rule_override(transcript)
    probabilities = MODEL.predict_proba_one(transcript)
    ml_category = max(probabilities, key=probabilities.get)
    ml_confidence = float(probabilities[ml_category])
    category = override or ml_category
    confidence = 0.95 if override else ml_confidence

    return TriageResult(
        category=category,
        confidence=round(confidence, 3),
        summary=summarize_issue(transcript),
        next_action=next_action_for(category),
        transcript=transcript,
        source_type=source_type,
        source_name=source_name,
    )


def read_text_file(file_path: str | Path) -> str:
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED_TEXT_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_TEXT_EXTENSIONS))
        raise ValueError(f"Unsupported text/message format {path.suffix!r}. Supported formats: {allowed}")
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def transcribe_audio(
    audio_path: str | Path,
    *,
    model_size: str = "base",
    language: Optional[str] = None,
    task: str = "translate",
) -> str:
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio/video file not found: {audio_path}")
    if path.suffix.lower() not in SUPPORTED_AUDIO_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_AUDIO_VIDEO_EXTENSIONS))
        raise ValueError(f"Unsupported audio/video format {path.suffix!r}. Supported formats: {allowed}")
    if task not in SUPPORTED_WHISPER_TASKS:
        raise ValueError(f"task must be one of {sorted(SUPPORTED_WHISPER_TASKS)}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found. Install ffmpeg, restart VS Code/terminal, and try again.")

    try:
        import whisper
    except ImportError as exc:
        raise ImportError("Install Whisper first: pip install openai-whisper") from exc

    stt_model = whisper.load_model(model_size)
    options = {"fp16": False, "task": task}
    if language:
        options["language"] = language

    result = stt_model.transcribe(str(path), **options)
    transcript = result.get("text", "").strip()
    if not transcript:
        raise ValueError("Transcription returned empty text. Check audio quality, file format, and language setting.")
    return transcript


def classify_audio_file(
    audio_path: str | Path,
    *,
    model_size: str = "base",
    language: Optional[str] = None,
    task: str = "translate",
) -> TriageResult:
    transcript = transcribe_audio(audio_path, model_size=model_size, language=language, task=task)
    return classify_transcript(transcript, source_type="audio_video", source_name=Path(audio_path).name)

