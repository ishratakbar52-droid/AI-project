"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           AI-Generated Text Detection  —  Full PDF Pipeline                 ║
║                                                                              ║
║  PIPELINE STEPS                                                              ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║  1. Extract text from a PDF (pdfplumber)                                     ║
║  2. Tokenize text into sentences (NLTK or regex fallback)                    ║
║  3. Score each sentence  (random placeholder → swap in ML model later)       ║
║  4. Classify + compute dynamic color intensity from score                    ║
║  5. Generate a color-coded output PDF (ReportLab)                            ║
║                                                                              ║
║  HOW TO RUN                                                                  ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║  pip install pdfplumber reportlab nltk                                       ║
║  python ai_pdf_pipeline.py --input paper.pdf --output result.pdf             ║
║                                                                              ║
║  Or call directly from Python / Streamlit:                                   ║
║      from ai_pdf_pipeline import run_pipeline                                ║
║      results, out_path = run_pipeline("paper.pdf", "result.pdf")             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import re
import sys
import random
import argparse
from io import BytesIO
from pathlib import Path
from datetime import datetime

# ── PDF reading ───────────────────────────────────────────────────────────────
import pdfplumber

# ── PDF generation ────────────────────────────────────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, HRFlowable, KeepTogether,
)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 ─ CONFIGURATION  (tweak these without touching logic)
# ══════════════════════════════════════════════════════════════════════════════

# Sentences with score > this value are labelled AI-Generated
THRESHOLD = 0.5

# ── Red family  (AI-Generated) ────────────────────────────────────────────────
# Each tuple is (R, G, B) in 0-255.
# "LIGHT" is used when score is just above 0.5 (low confidence).
# "DARK"  is used when score approaches 1.0  (high confidence).
AI_BG_LIGHT     = (255, 240, 240)   # pale blush
AI_BG_DARK      = (160,  15,  15)   # deep crimson
AI_BORDER_LIGHT = (255, 190, 190)   # soft pink
AI_BORDER_DARK  = (110,   0,   0)   # dark maroon
AI_TEXT_LIGHT   = (153,  27,  27)   # dark red text (on light bg)
AI_TEXT_DARK    = (255, 255, 255)   # white text    (on dark  bg)
AI_DARK_TEXT_THRESHOLD = 0.78       # score above this → switch to white text

# ── Green family  (Human-Written) ─────────────────────────────────────────────
HUMAN_BG_LIGHT     = (240, 255, 245)   # pale mint
HUMAN_BG_DARK      = ( 15, 110,  45)   # deep forest green
HUMAN_BORDER_LIGHT = (160, 225, 180)   # soft sage
HUMAN_BORDER_DARK  = (  0,  75,  25)   # dark pine
HUMAN_TEXT_LIGHT   = ( 22, 101,  52)   # dark green text (on light bg)
HUMAN_TEXT_DARK    = (255, 255, 255)   # white text      (on dark  bg)
HUMAN_DARK_TEXT_THRESHOLD = 0.18       # score below this → switch to white text

# ── Layout ────────────────────────────────────────────────────────────────────
PAGE_MARGIN_MM  = 18    # left/right/top/bottom margin in millimeters
CARD_GAP_MM     = 1.8   # vertical gap between sentence cards


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 ─ STEP 1: PDF TEXT EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_text(pdf_source) -> str:
    """
    Extract plain text from every page of a PDF.

    Args:
        pdf_source: A file path (str / Path) OR a BytesIO object
                    (useful when receiving uploads from Streamlit).

    Returns:
        A single string containing all text from all pages,
        with blank lines between page sections.

    Raises:
        FileNotFoundError: if a file path is given but doesn't exist.
        ValueError:        if the PDF has no extractable text layer
                           (e.g. it is a scanned image PDF).
    """
    # If a path was given, verify it exists before opening
    if isinstance(pdf_source, (str, Path)):
        path = Path(pdf_source)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_source}")

    page_texts = []

    # pdfplumber.open() accepts both file paths and file-like objects (BytesIO)
    with pdfplumber.open(pdf_source) as pdf:
        total = len(pdf.pages)
        print(f"  [Extract] {total} page(s) found")

        for i, page in enumerate(pdf.pages, 1):
            raw = page.extract_text()       # returns None for image pages
            if raw:
                # Normalise whitespace: collapse 3+ newlines → 2, strip edges
                cleaned = re.sub(r'\n{3,}', '\n\n', raw).strip()
                page_texts.append(cleaned)
                print(f"  [Extract] Page {i}/{total}: {len(cleaned)} chars")
            else:
                print(f"  [Extract] Page {i}/{total}: no text layer (skipped)")

    full_text = "\n\n".join(page_texts)

    if not full_text.strip():
        raise ValueError(
            "No text could be extracted. "
            "The PDF may be scanned — add OCR support with pytesseract."
        )

    print(f"  [Extract] Done — {len(full_text)} total characters\n")
    return full_text


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 ─ STEP 2: SENTENCE TOKENIZATION
# ══════════════════════════════════════════════════════════════════════════════

def tokenize(text: str) -> list[str]:
    """
    Split a block of text into individual sentences.

    Tries NLTK first (more accurate). Falls back to a regex tokenizer
    automatically if NLTK is not installed — no crash, no config needed.

    Args:
        text: Raw text from extract_text().

    Returns:
        List of sentence strings, filtered to remove very short fragments
        (< 15 characters) like page numbers or orphaned headings.
    """
    sentences = _try_nltk(text) or _regex_split(text)

    # Final clean-up: strip whitespace, drop fragments under 15 chars
    sentences = [s.strip() for s in sentences if len(s.strip()) >= 15]
    print(f"  [Tokenize] {len(sentences)} sentences\n")
    return sentences


def _try_nltk(text: str) -> list[str] | None:
    """
    Attempt to tokenize with NLTK's Punkt tokenizer.
    Returns None (silently) if NLTK is not installed.
    """
    try:
        import nltk
        # Download the tokenizer data the first time (silent after that)
        nltk.download("punkt",     quiet=True)
        nltk.download("punkt_tab", quiet=True)
        return nltk.sent_tokenize(text)
    except ImportError:
        print("  [Tokenize] NLTK not found — using regex fallback")
        return None


def _regex_split(text: str) -> list[str]:
    """
    Pure-regex sentence splitter.
    Good enough for well-formatted academic/professional text.
    Replace with NLTK for better handling of abbreviations.
    """
    # Merge hyphenated line-breaks: "predic-\ntion" → "prediction"
    text = re.sub(r'-\n', '', text)
    # Collapse all line breaks to spaces
    text = re.sub(r'\n+', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r' {2,}', ' ', text)

    # Split at . ! ? followed by whitespace + capital letter / quote
    pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\'(])')
    return pattern.split(text)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 ─ STEP 3: SENTENCE SCORING
# ══════════════════════════════════════════════════════════════════════════════

def score_sentence(sentence: str) -> float:
    """
    Return a confidence score in [0.0, 1.0] — higher = more likely AI-written.

    CURRENT IMPLEMENTATION: random placeholder.

    ╔═════════════════════════════════════════════════════════════════╗
    ║  HOW TO PLUG IN A REAL ML MODEL                                 ║
    ╠═════════════════════════════════════════════════════════════════╣
    ║  Option A — scikit-learn (TF-IDF + LogisticRegression)          ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  import joblib                                                  ║
    ║  _vec, _clf = joblib.load("model.pkl")                          ║
    ║  def score_sentence(s):                                         ║
    ║      return _clf.predict_proba(_vec.transform([s]))[0][1]       ║
    ║                                                                 ║
    ║  Option B — Hugging Face Transformers                           ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  from transformers import pipeline                              ║
    ║  _det = pipeline("text-classification",                         ║
    ║                  model="roberta-base-openai-detector")          ║
    ║  def score_sentence(s):                                         ║
    ║      r = _det(s[:512])[0]                                       ║
    ║      return r["score"] if r["label"]=="FAKE" else 1-r["score"]  ║
    ╚═════════════════════════════════════════════════════════════════╝
    """
    return random.random()   # ← replace this line with your model


def classify(score: float) -> str:
    """Return 'AI-Generated' or 'Human-Written' based on threshold."""
    return "AI-Generated" if score > THRESHOLD else "Human-Written"


def analyse(sentences: list[str]) -> list[dict]:
    """
    Score and classify every sentence.

    Returns a list of dicts, each with keys:
        sentence : str   — original text
        score    : float — prediction confidence
        label    : str   — 'AI-Generated' or 'Human-Written'
    """
    results = []
    for s in sentences:
        sc = round(score_sentence(s), 4)
        results.append({"sentence": s, "score": sc, "label": classify(sc)})

    ai_n  = sum(1 for r in results if r["label"] == "AI-Generated")
    hum_n = len(results) - ai_n
    print(f"  [Analyse] {len(results)} sentences scored")
    print(f"  [Analyse] AI-Generated: {ai_n}  |  Human-Written: {hum_n}\n")
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 ─ STEP 4: DYNAMIC COLOR CALCULATION
# ══════════════════════════════════════════════════════════════════════════════

def _lerp(a: tuple, b: tuple, t: float) -> colors.Color:
    """
    Linear interpolation between two RGB tuples.

    lerp blends two values: result = a + (b - a) * t
        t = 0.0  →  returns color A  (light, low-confidence end)
        t = 1.0  →  returns color B  (dark,  high-confidence end)
        t = 0.5  →  midpoint between A and B

    Applied per-channel (R, G, B separately) then converted to
    ReportLab's 0-1 float format.
    """
    t = max(0.0, min(1.0, t))   # clamp to [0, 1] for safety
    r = a[0] + (b[0] - a[0]) * t
    g = a[1] + (b[1] - a[1]) * t
    b_ = a[2] + (b[2] - a[2]) * t
    return colors.Color(r / 255, g / 255, b_ / 255)


def get_colors(score: float, is_ai: bool) -> tuple:
    """
    Compute background, border, and text colors for one sentence card,
    based on the prediction score and its class.

    COLOR INTENSITY LOGIC
    ─────────────────────
    We measure how far the score is from the 0.5 threshold and call
    that the "intensity" (0 = at threshold, 1 = maximum confidence):

        AI    → intensity = (score - 0.5) / 0.5   (maps 0.5→1.0 to 0→1)
        Human → intensity = (0.5 - score) / 0.5   (maps 0.5→0.0 to 0→1)

    Then lerp between LIGHT and DARK anchors using intensity.

    Returns:
        (background_color, border_color, text_color)  — all ReportLab Colors
    """
    if is_ai:
        intensity = (score - 0.5) / 0.5
        bg     = _lerp(AI_BG_LIGHT,     AI_BG_DARK,     intensity)
        border = _lerp(AI_BORDER_LIGHT,  AI_BORDER_DARK, intensity)
        txt_rgb = AI_TEXT_DARK if score >= AI_DARK_TEXT_THRESHOLD else AI_TEXT_LIGHT
    else:
        intensity = (0.5 - score) / 0.5
        bg     = _lerp(HUMAN_BG_LIGHT,     HUMAN_BG_DARK,     intensity)
        border = _lerp(HUMAN_BORDER_LIGHT,  HUMAN_BORDER_DARK, intensity)
        txt_rgb = HUMAN_TEXT_DARK if score <= HUMAN_DARK_TEXT_THRESHOLD else HUMAN_TEXT_LIGHT

    text = colors.Color(txt_rgb[0] / 255, txt_rgb[1] / 255, txt_rgb[2] / 255)
    return bg, border, text


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 ─ STEP 5 & 6: REPORTLAB PDF GENERATION
# ══════════════════════════════════════════════════════════════════════════════

# ── Shared non-dynamic colors ─────────────────────────────────────────────────
C_SLATE   = colors.HexColor("#1E293B")   # dark header / heading text
C_MUTED   = colors.HexColor("#64748B")   # captions, index numbers
C_ACCENT  = colors.HexColor("#6366F1")   # indigo divider line
C_WHITE   = colors.white

# Full content width = A4 width − left margin − right margin
CONTENT_W = A4[0] - 2 * (PAGE_MARGIN_MM * mm)


def _styles() -> dict:
    """
    Build and return all ParagraphStyle objects used in the PDF.
    Defining them here keeps the rest of the code clean.
    """
    base = getSampleStyleSheet()
    return {
        "report_title": ParagraphStyle(
            "report_title", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=20,
            textColor=C_WHITE, alignment=TA_CENTER, spaceAfter=3,
        ),
        "report_sub": ParagraphStyle(
            "report_sub", parent=base["Normal"],
            fontName="Helvetica", fontSize=9,
            textColor=colors.HexColor("#CBD5E1"), alignment=TA_CENTER,
        ),
        "section_heading": ParagraphStyle(
            "section_heading", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=12,
            textColor=C_SLATE, spaceBefore=12, spaceAfter=5,
        ),
        "caption": ParagraphStyle(
            "caption", parent=base["Normal"],
            fontName="Helvetica-Oblique", fontSize=8,
            textColor=C_MUTED, alignment=TA_CENTER, spaceAfter=6,
        ),
        "caption_left": ParagraphStyle(
            "caption_left", parent=base["Normal"],
            fontName="Helvetica", fontSize=8, textColor=C_MUTED,
        ),
        "legend_ai": ParagraphStyle(
            "legend_ai", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=8.5,
            textColor=colors.HexColor("#B91C1C"),
        ),
        "legend_human": ParagraphStyle(
            "legend_human", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=8.5,
            textColor=colors.HexColor("#166534"),
        ),
    }


# ── Sub-builders ──────────────────────────────────────────────────────────────

def _header_block(source_name: str, styles: dict) -> Table:
    """Dark banner at the top of the report."""
    ts = datetime.now().strftime("%d %B %Y  %H:%M")
    rows = [
        [Paragraph("AI-Generated Text Detection Report", styles["report_title"])],
        [Paragraph(
            f"Source: {source_name}  •  Analysed: {ts}  •  Threshold: {THRESHOLD}",
            styles["report_sub"])],
    ]
    t = Table(rows, colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_SLATE),
        ("TOPPADDING",    (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LEFTPADDING",   (0, 0), (-1, -1), 14),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 14),
    ]))
    return t


def _legend_block(styles: dict) -> Table:
    """Two-cell color key explaining red = AI, green = Human."""
    left  = Paragraph("[AI]  Red  → AI-Generated   (score &gt; 0.5, darker = more confident)",
                       styles["legend_ai"])
    right = Paragraph("[HW]  Green → Human-Written  (score ≤ 0.5, darker = more confident)",
                       styles["legend_human"])
    t = Table([[left, right]], colWidths=[CONTENT_W * 0.5, CONTENT_W * 0.5])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (0, 0), colors.HexColor("#FFF0F0")),
        ("BACKGROUND",    (1, 0), (1, 0), colors.HexColor("#F0FFF4")),
        ("BOX",           (0, 0), (0, 0), 0.5, colors.HexColor("#EF4444")),
        ("BOX",           (1, 0), (1, 0), 0.5, colors.HexColor("#22C55E")),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
    ]))
    return t


def _summary_block(results: list[dict], styles: dict) -> Table:
    """Statistics table: totals, percentages, average score."""
    total    = len(results)
    ai_n     = sum(1 for r in results if r["label"] == "AI-Generated")
    hum_n    = total - ai_n
    avg_sc   = sum(r["score"] for r in results) / total if total else 0
    ai_pct   = ai_n  / total * 100 if total else 0
    hum_pct  = hum_n / total * 100 if total else 0

    # Build header + data rows
    rows = [
        [Paragraph("<b>Metric</b>", styles["caption"]),
         Paragraph("<b>Value</b>",  styles["caption"])],
        ["Total Sentences",           str(total)],
        ["AI-Generated",              f"{ai_n}  ({ai_pct:.1f}%)"],
        ["Human-Written",             f"{hum_n}  ({hum_pct:.1f}%)"],
        ["Average Score",             f"{avg_sc:.4f}"],
        ["Classification Threshold",  str(THRESHOLD)],
    ]

    col_w = [CONTENT_W * 0.55, CONTENT_W * 0.45]
    t = Table(rows, colWidths=col_w, hAlign="LEFT")
    t.setStyle(TableStyle([
        # Header row
        ("BACKGROUND",    (0, 0), (-1, 0),  C_SLATE),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  C_WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),  9),
        # Data rows
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1), 9),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1),
         [colors.HexColor("#F1F5F9"), colors.white]),
        # Padding & borders
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 9),
        ("BOX",           (0, 0), (-1, -1), 0.5, C_MUTED),
        ("LINEBELOW",     (0, 0), (-1, 0),  0.5, C_MUTED),
    ]))
    return t


def _sentence_card(result: dict, index: int, styles: dict) -> Table:
    """
    One color-coded card for a single sentence.

    Card layout (2-column Table):
    ┌─────┬───────────────────────────────────────────────────┐
    │ #N  │ Sentence text here …                              │
    │     │ [AI] AI-Generated   Score: 0.87  [████████░░]    │
    └─────┴───────────────────────────────────────────────────┘

    COLOR INTENSITY: background, border, and text are all computed
    dynamically by get_colors() based on the prediction score.
    """
    is_ai  = result["label"] == "AI-Generated"
    score  = result["score"]
    bg, border, text_col = get_colors(score, is_ai)

    # Score bar: █ for every 10% of score (10 blocks total)
    filled    = int(score * 10)
    score_bar = "█" * filled + "░" * (10 - filled)

    # Muted annotation color: white-ish on dark cards, grey on light cards
    dark_card = (is_ai and score >= AI_DARK_TEXT_THRESHOLD) or \
                (not is_ai and score <= HUMAN_DARK_TEXT_THRESHOLD)
    muted_hex = "#DDDDDD" if dark_card else "#94A3B8"

    tag = "AI" if is_ai else "HW"

    # ── Sentence paragraph style (dynamic text color per card) ────────────────
    # We must create a new ParagraphStyle per card because each may need
    # a different text color. Unique names prevent ReportLab's style cache
    # from reusing a previous card's color.
    sent_style = ParagraphStyle(
        f"s_{index}",
        parent=getSampleStyleSheet()["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=text_col,
        leading=15,
        leftIndent=4,
        rightIndent=4,
    )
    badge_style = ParagraphStyle(
        f"b_{index}",
        parent=getSampleStyleSheet()["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        textColor=text_col,
    )

    sent_para  = Paragraph(result["sentence"], sent_style)
    badge_para = Paragraph(
        f'[{tag}]  {result["label"]}'
        f'  <font color="{muted_hex}">Score: {score}  [{score_bar}]</font>',
        badge_style,
    )
    index_para = Paragraph(
        f'<font color="{muted_hex}"><b>{index}</b></font>',
        styles["caption"],
    )

    # 2-column layout: narrow index column | wide content column
    idx_col_w  = 9 * mm
    text_col_w = CONTENT_W - idx_col_w

    card = Table(
        [[index_para, sent_para],
         ["",         badge_para]],
        colWidths=[idx_col_w, text_col_w],
    )
    card.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), bg),
        ("LINEAFTER",     (0, 0), (0, -1),  2.5, border),  # left accent stripe
        ("BOX",           (0, 0), (-1, -1), 0.6, border),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (0, -1),  5),
        ("LEFTPADDING",   (1, 0), (1, -1),  8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))
    return card


# ── Main PDF builder ──────────────────────────────────────────────────────────

def build_pdf(results: list[dict],
              output_target,
              source_name: str = "document.pdf") -> None:
    """
    Assemble and save the full color-coded analysis PDF.

    Args:
        results:       List of dicts from analyse().
        output_target: A file path (str/Path) OR a BytesIO object.
                       BytesIO is used by the Streamlit app so no temp
                       file needs to be written to disk.
        source_name:   Original filename shown in the report header.
    """
    doc = SimpleDocTemplate(
        output_target,
        pagesize=A4,
        leftMargin=PAGE_MARGIN_MM * mm,
        rightMargin=PAGE_MARGIN_MM * mm,
        topMargin=PAGE_MARGIN_MM * mm,
        bottomMargin=PAGE_MARGIN_MM * mm,
    )

    st = _styles()
    story = []

    # ── 1. Header banner ──────────────────────────────────────────────────────
    story.append(_header_block(source_name, st))
    story.append(Spacer(1, 5 * mm))

    # ── 2. Colour legend ──────────────────────────────────────────────────────
    story.append(_legend_block(st))
    story.append(Spacer(1, 4 * mm))

    # ── 3. Summary statistics ─────────────────────────────────────────────────
    story.append(Paragraph("Summary Statistics", st["section_heading"]))
    story.append(_summary_block(results, st))
    story.append(Spacer(1, 5 * mm))
    story.append(HRFlowable(width="100%", thickness=1.2,
                             color=C_ACCENT, spaceAfter=4 * mm))

    # ── 4. Per-sentence cards ─────────────────────────────────────────────────
    story.append(Paragraph("Sentence-by-Sentence Analysis", st["section_heading"]))
    story.append(Paragraph(
        "Cards are shaded light → dark based on prediction confidence. "
        "Darker shading = stronger signal. Score bar: [████░░░░░░] = 0.4.",
        st["caption"],
    ))
    story.append(Spacer(1, 2 * mm))

    for i, result in enumerate(results, 1):
        # KeepTogether prevents a card from being split across pages
        story.append(KeepTogether([
            _sentence_card(result, i, st),
            Spacer(1, CARD_GAP_MM * mm),
        ]))

    doc.build(story)
    print(f"  [PDF] Report saved → {output_target if isinstance(output_target, (str, Path)) else 'BytesIO buffer'}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 ─ PUBLIC PIPELINE ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(input_pdf, output_pdf=None) -> tuple[list[dict], object]:
    """
    Run the complete end-to-end pipeline.

    Args:
        input_pdf:  File path (str/Path) or BytesIO of the source PDF.
        output_pdf: Where to write the result.
                    • str/Path → writes to that file
                    • None     → writes to a new BytesIO and returns it
                                 (used by the Streamlit app)

    Returns:
        (results, output)
            results : list of sentence dicts (sentence, score, label)
            output  : the output path or BytesIO object
    """
    print("=" * 56)
    print("  AI Text Detection Pipeline")
    print("=" * 56)

    # Determine source name for the report header
    if isinstance(input_pdf, (str, Path)):
        source_name = Path(input_pdf).name
    else:
        source_name = "uploaded_document.pdf"

    # Determine output target
    if output_pdf is None:
        output_target = BytesIO()
    else:
        output_target = output_pdf

    print("\n[1/4] Extracting text …")
    text = extract_text(input_pdf)

    print("[2/4] Tokenizing sentences …")
    sentences = tokenize(text)
    if not sentences:
        raise ValueError("No sentences found after tokenization.")

    print("[3/4] Scoring & classifying …")
    results = analyse(sentences)

    print("[4/4] Building PDF …")
    build_pdf(results, output_target, source_name=source_name)

    # If BytesIO, rewind so the caller can read from position 0
    if isinstance(output_target, BytesIO):
        output_target.seek(0)

    print("\n" + "=" * 56)
    print("  Done!")
    print("=" * 56 + "\n")
    return results, output_target


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 ─ COMMAND-LINE INTERFACE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI-Generated Text Detection — PDF Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ai_pdf_pipeline.py --input paper.pdf --output result.pdf
  python ai_pdf_pipeline.py --input thesis.pdf          # auto-names output
        """,
    )
    parser.add_argument("--input",  "-i", required=True,
                        help="Path to the source PDF file")
    parser.add_argument("--output", "-o", default=None,
                        help="Output PDF path (default: <input>_analysed.pdf)")
    args = parser.parse_args()

    if args.output is None:
        stem = Path(args.input).stem
        args.output = str(Path(args.input).parent / f"{stem}_analysed.pdf")

    run_pipeline(args.input, args.output)
