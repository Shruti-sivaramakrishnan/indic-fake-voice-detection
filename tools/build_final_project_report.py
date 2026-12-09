"""Build the final Voice Guard project closure report."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "Voice_Guard_Final_Project_Report.docx"
ASSETS = ROOT / ".final_report_assets"
NAVY = "16283D"
BLUE = "3157D5"
PALE_BLUE = "EFF4FF"
PALE_GRAY = "F5F7FA"
GRAY = "667085"
LINE = "D9D9D9"


def font(size: int, bold: bool = False):
    paths = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_json(relative: str):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def shade(cell, fill: str) -> None:
    props = cell._tc.get_or_add_tcPr()
    node = props.find(qn("w:shd"))
    if node is None:
        node = OxmlElement("w:shd")
        props.append(node)
    node.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=110, start=120, bottom=110, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    props = table._tbl.tblPr
    borders = props.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        props.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "4")
        node.set(qn("w:color"), LINE)


def configure(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.68)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)

    styles = document.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10.8)
    styles["Normal"].font.color.rgb = RGBColor(30, 41, 59)
    styles["Normal"].paragraph_format.space_after = Pt(7)
    styles["Normal"].paragraph_format.line_spacing = 1.12
    styles["Title"].font.name = "Aptos Display"
    styles["Title"].font.size = Pt(30)
    styles["Title"].font.bold = True
    styles["Title"].font.color.rgb = RGBColor(0, 0, 0)
    title_properties = styles["Title"].element.get_or_add_pPr()
    title_border = title_properties.find(qn("w:pBdr"))
    if title_border is not None:
        title_properties.remove(title_border)
    styles["Subtitle"].font.name = "Aptos"
    styles["Subtitle"].font.size = Pt(14)
    styles["Subtitle"].font.color.rgb = RGBColor(45, 55, 72)
    for level, size in ((1, 20), (2, 14)):
        style = styles[f"Heading {level}"]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(4)
        style.paragraph_format.space_after = Pt(8)

    header = section.header.paragraphs[0]
    header.text = "VOICE GUARD  |  FINAL PROJECT REPORT"
    header.runs[0].font.name = "Aptos"
    header.runs[0].font.size = Pt(8.5)
    header.runs[0].font.bold = True
    header.runs[0].font.color.rgb = RGBColor.from_string(GRAY)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Project closure report  |  9 December 2026  |  ")
    run.font.size = Pt(8.5)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)


def page(document: Document, title: str, section_label: str) -> None:
    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    label = document.add_paragraph()
    label.paragraph_format.space_after = Pt(3)
    run = label.add_run(section_label.upper())
    run.bold = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor.from_string(BLUE)
    document.add_heading(title, level=1)


def para(document: Document, text: str, lead: str | None = None) -> None:
    paragraph = document.add_paragraph()
    if lead and text.startswith(lead):
        paragraph.add_run(lead).bold = True
        paragraph.add_run(text[len(lead) :])
    else:
        paragraph.add_run(text)


def bullets(document: Document, items) -> None:
    for item in items:
        paragraph = document.add_paragraph(item, style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(4)


def table(document: Document, headers, rows, widths=None, center_columns=()) -> None:
    grid = document.add_table(rows=1, cols=len(headers))
    grid.autofit = False
    grid.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for index, (cell, heading) in enumerate(zip(grid.rows[0].cells, headers)):
        shade(cell, NAVY)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        run = cell.paragraphs[0].add_run(str(heading))
        run.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.font.size = Pt(9)
        if widths:
            cell.width = Inches(widths[index])
    for row_index, values in enumerate(rows):
        cells = grid.add_row().cells
        for index, (cell, value) in enumerate(zip(cells, values)):
            if row_index % 2 == 0:
                shade(cell, PALE_BLUE)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            if index in center_columns:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(str(value))
            run.font.size = Pt(9)
            if widths:
                cell.width = Inches(widths[index])
    set_table_borders(grid)
    after = document.add_paragraph()
    after.paragraph_format.space_after = Pt(2)


def add_figure(document: Document, path: Path, caption: str, width=6.85) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    caption_p = document.add_paragraph(caption)
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.space_after = Pt(8)
    for run in caption_p.runs:
        run.font.size = Pt(8.5)
        run.font.italic = True
        run.font.color.rgb = RGBColor.from_string(GRAY)


def wrap(draw, text: str, font_obj, max_width: int):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textbbox((0, 0), trial, font=font_obj)[2] <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def flow_diagram(path: Path, title: str, nodes, subtitle: str = "") -> None:
    width, height = 1800, 850
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), title, fill="#000000", font=font(42, True))
    if subtitle:
        draw.text((72, 105), subtitle, fill="#667085", font=font(24))
    n = len(nodes)
    gap = 34
    box_width = (width - 140 - gap * (n - 1)) // n
    y, box_height = 250, 330
    for index, (heading, body) in enumerate(nodes):
        x = 70 + index * (box_width + gap)
        draw.rounded_rectangle(
            (x, y, x + box_width, y + box_height),
            radius=28,
            fill="#F4F6FF" if index % 2 == 0 else "#F7F9FC",
            outline="#C9D2EA",
            width=3,
        )
        draw.ellipse((x + 24, y + 24, x + 72, y + 72), fill="#3157D5")
        number = str(index + 1)
        number_box = draw.textbbox((0, 0), number, font=font(23, True))
        draw.text(
            (x + 48 - (number_box[2] - number_box[0]) / 2, y + 47 - (number_box[3] - number_box[1]) / 2),
            number,
            fill="white",
            font=font(23, True),
        )
        draw.text((x + 24, y + 102), heading, fill="#16283D", font=font(28, True))
        lines = wrap(draw, body, font(22), box_width - 48)
        for line_index, line in enumerate(lines[:6]):
            draw.text((x + 24, y + 156 + line_index * 34), line, fill="#475467", font=font(22))
        if index < n - 1:
            arrow_x = x + box_width + 7
            arrow_y = y + box_height // 2
            draw.line((arrow_x, arrow_y, arrow_x + gap - 14, arrow_y), fill="#667085", width=4)
            draw.polygon(
                [(arrow_x + gap - 14, arrow_y), (arrow_x + gap - 27, arrow_y - 9), (arrow_x + gap - 27, arrow_y + 9)],
                fill="#667085",
            )
    image.save(path)


def architecture_diagram(path: Path) -> None:
    image = Image.new("RGB", (1800, 960), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), "Voice Guard system architecture", fill="black", font=font(42, True))
    layers = [
        ("User interface", ["Quick clip", "Long call", "Guidance and exports"], "#EFF4FF"),
        ("Orchestration", ["Input validation", "Window analysis", "ASR and diarization"], "#F7F9FC"),
        ("Detection and analysis", ["XLS R encoder", "Graph attention head", "Conversation cue engine"], "#EEF9F4"),
        ("Evidence", ["Scores and timeline", "Codec comparison", "JSON CSV PDF reports"], "#FFF7ED"),
    ]
    y = 155
    for layer_index, (label, items, fill) in enumerate(layers):
        draw.rounded_rectangle((70, y, 1730, y + 150), radius=24, fill=fill, outline="#D0D5DD", width=3)
        draw.text((98, y + 20), label, fill="#16283D", font=font(27, True))
        item_x = 440
        for item in items:
            draw.rounded_rectangle((item_x, y + 34, item_x + 360, y + 116), radius=18, fill="white", outline="#CBD5E1", width=2)
            box = draw.textbbox((0, 0), item, font=font(22, True))
            draw.text((item_x + 180 - (box[2] - box[0]) / 2, y + 75 - (box[3] - box[1]) / 2), item, fill="#344054", font=font(22, True))
            item_x += 395
        if layer_index < len(layers) - 1:
            draw.line((900, y + 150, 900, y + 185), fill="#667085", width=4)
            draw.polygon([(900, y + 185), (890, y + 168), (910, y + 168)], fill="#667085")
        y += 195
    image.save(path)


def bar_chart(path: Path, title: str, labels, values, maximum, suffix="%", colors=None) -> None:
    image = Image.new("RGB", (1600, 820), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), title, fill="black", font=font(42, True))
    colors = colors or ["#3157D5"] * len(values)
    for index, (label, value, color) in enumerate(zip(labels, values, colors)):
        y = 155 + index * 120
        draw.text((70, y + 9), label, fill="#344054", font=font(27, True))
        draw.rounded_rectangle((500, y, 1360, y + 62), radius=18, fill="#E9EDF3")
        extent = 860 * max(0, min(value, maximum)) / maximum
        if extent > 0:
            draw.rounded_rectangle((500, y, 500 + extent, y + 62), radius=18, fill=color)
        draw.text((1390, y + 12), f"{value:g}{suffix}", fill="#16283D", font=font(26, True))
    image.save(path)


def line_chart(path: Path, title: str, values) -> None:
    image = Image.new("RGB", (1600, 820), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), title, fill="black", font=font(42, True))
    left, top, right, bottom = 140, 155, 1490, 690
    draw.line((left, bottom, right, bottom), fill="#98A2B3", width=3)
    draw.line((left, top, left, bottom), fill="#98A2B3", width=3)
    maximum = max(values) * 1.08
    points = []
    for index, value in enumerate(values):
        x = left + index * (right - left) / (len(values) - 1)
        y = bottom - value / maximum * (bottom - top)
        points.append((x, y))
    draw.line(points, fill="#3157D5", width=6, joint="curve")
    for index, (x, y) in enumerate(points):
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#3157D5")
        draw.text((x - 10, bottom + 18), str(index + 1), fill="#667085", font=font(18))
    draw.text((70, 190), f"Start {values[0] * 100:.1f}%", fill="#667085", font=font(24))
    draw.text((70, 230), f"Best {min(values) * 100:.2f}%", fill="#3157D5", font=font(24, True))
    draw.text((650, 750), "Training epoch", fill="#667085", font=font(22))
    image.save(path)


def prepare_assets() -> dict[str, Path]:
    ASSETS.mkdir(exist_ok=True)
    assets = {
        "architecture": ASSETS / "architecture.png",
        "quick_flow": ASSETS / "quick_flow.png",
        "guidance_flow": ASSETS / "guidance_flow.png",
        "call_flow": ASSETS / "call_flow.png",
        "training": ASSETS / "training_eer.png",
        "robustness": ASSETS / "robustness_eer.png",
        "long_call": ASSETS / "long_call.png",
        "validation": ASSETS / "conversation_validation.png",
    }
    architecture_diagram(assets["architecture"])
    flow_diagram(
        assets["quick_flow"],
        "Quick clip user flow",
        [
            ("Choose mode", "Select Quick Clip from the full-width mode switch."),
            ("Upload", "Add a one to thirty second recording in a supported format."),
            ("Review", "Read the three-way result and model score."),
            ("Act safely", "Follow verdict-aware guidance, then compare channels or export the report."),
        ],
    )
    flow_diagram(
        assets["guidance_flow"],
        "Post-prediction safety flow",
        [
            ("Pause", "Do not pay, share codes, or follow an urgent request before verification."),
            ("Verify", "Use a trusted number that was not supplied in the suspicious contact."),
            ("Preserve", "Keep original audio, call details, messages, and transaction records."),
            ("Report", "Choose Chakshu, 1930, cybercrime.gov.in, or emergency help as appropriate."),
        ],
    )
    flow_diagram(
        assets["call_flow"],
        "Long call user flow",
        [
            ("Upload", "Add a thirty second to fifteen minute call recording."),
            ("Timeline", "Review window scores and flagged time ranges."),
            ("Conversation", "Transcribe, cluster speakers, and inspect cue categories."),
            ("Export", "Download window data or a PDF summary."),
        ],
    )
    history = load_json("checkpoints/step6_summary.json")["history"]
    line_chart(assets["training"], "Validation equal error rate by epoch", [row["val_eer"] for row in history])
    robustness = load_json("evaluation/robustness/robustness_summary.json")
    bar_chart(
        assets["robustness"],
        "Historical equal error rate by audio condition",
        ["Clean", "Opus 16 kbps", "MUSAN 10 dB"],
        [round(robustness[key]["eer_percent"], 2) for key in ("clean", "opus_16kbps", "musan_10db")],
        32,
        "%",
        ["#3157D5", "#5775D9", "#D92D20"],
    )
    long_call = load_json("evaluation/long_call_acceptance/long_call_acceptance.json")["summary"]
    bar_chart(
        assets["long_call"],
        "Long call feature acceptance",
        ["Boundary passes", "Boundary misses", "All real false flags"],
        [long_call["spliced_boundary_passes"], long_call["spliced_calls"] - long_call["spliced_boundary_passes"], int(long_call["max_all_real_flagged_share"] * 100)],
        5,
        "",
        ["#079455", "#F79009", "#3157D5"],
    )
    conversation = load_json("evaluation/conversation_validation/validation_summary.json")["overall"]
    bar_chart(
        assets["validation"],
        "Conversation regression fixture",
        ["Risk accuracy", "Category F1", "Benign false positive rate"],
        [round(conversation["risk_accuracy"] * 100), round(conversation["category_f1"] * 100), round(conversation["false_positive_rate"] * 100)],
        100,
        "%",
        ["#079455", "#3157D5", "#667085"],
    )
    return assets


def build() -> None:
    assets = prepare_assets()
    training = load_json("checkpoints/step6_summary.json")
    threshold = load_json("evaluation/threshold_orientation_audit.json")
    robustness = load_json("evaluation/robustness/robustness_summary.json")
    long_call = load_json("evaluation/long_call_acceptance/long_call_acceptance.json")
    conversation = load_json("evaluation/conversation_validation/validation_summary.json")
    emotion = load_json("evaluation/emotion/per_emotion_eer.json")

    document = Document()
    configure(document)

    document.add_paragraph("VOICE GUARD", style="Subtitle")
    document.add_paragraph("Final Project Report", style="Title")
    document.add_paragraph(
        "Synthetic voice screening, user safety guidance, long call review, and multilingual conversation evidence",
        style="Subtitle",
    )
    document.add_paragraph("\n")
    para(
        document,
        "Voice Guard is complete as a research demonstration and presentation system. The repository now includes the original short-clip detector, verdict-aware safety guidance, official India reporting routes, codec comparison, long-call timeline, automatic transcription, multilingual conversation cues, anonymous speaker clustering, evidence exports, a polished Streamlit interface, and reproducible tests. This report records what was built, what the measured results show, and which limitations remain outside the project closure claim.",
    )
    table(
        document,
        ("Project item", "Closure status", "Evidence"),
        [
            ("Product workflow", "Complete", "Quick clip and long call modes with guided evidence review"),
            ("Feature implementation", "Complete", "Guidance, codec, timeline, ASR, cues, speakers, CSV and PDF"),
            ("Automated verification", "Pass", "79 repository tests after the guidance release"),
            ("Research claim", "Qualified", "Historical v1 evidence has known group overlap"),
        ],
        (2.05, 1.25, 3.35),
        (1,),
    )
    para(document, "Updated for project closure on 9 December 2026.")

    page(document, "Project purpose and completed scope", "1  Project overview")
    para(document, "Voice Guard helps a reviewer examine an audio clip or call for acoustic patterns associated with synthetic speech. It presents automated evidence and safety guidance rather than declaring identity, intent, or fraud.")
    table(
        document,
        ("Capability", "Delivered behavior", "Primary output"),
        [
            ("Quick clip screening", "Analyzes one to thirty seconds", "Three-way verdict and model score"),
            ("Transmission comparison", "Simulates Opus, G.711, and telephone-band audio", "Score and verdict stability"),
            ("Long call analysis", "Scores overlapping windows for up to fifteen minutes", "Timeline and flagged ranges"),
            ("Conversation analysis", "Transcribes and screens English, Hindi, Tamil, and Kannada", "Tone, risk, and cue categories"),
            ("Speaker-aware review", "Clusters anonymous acoustic speakers", "Speaker-linked transcript summaries"),
            ("Post-prediction guidance", "Explains verification, preservation, reporting, and account safety", "Verdict-aware next steps"),
            ("Evidence export", "Produces CSV and PDF outputs", "Shareable review artifacts"),
        ],
        (1.75, 3.05, 1.95),
    )
    para(document, "The final interface combines these capabilities without forcing the user to read every technical section. Secondary evidence is placed in tabs and appears only after the primary analysis succeeds.")

    page(document, "System architecture", "2  Technical design")
    add_figure(document, assets["architecture"], "Figure 1  Voice Guard processing and evidence layers")
    para(document, "The Streamlit interface binds every result to the SHA 256 hash of the selected audio. Replacing the upload clears stale results, robustness comparisons, conversation evidence, and exports before the next analysis.")
    bullets(document, [
        "The frozen XLS R frontend produces multilingual speech representations.",
        "An AASIST-inspired graph attention head produces the synthetic-speech score.",
        "Long calls reuse the same detector across overlapping speech-active windows.",
        "Whisper ASR, lexical cue analysis, and speaker clustering add separate conversation evidence.",
    ])

    page(document, "Detection model and decision policy", "3  Core model")
    table(
        document,
        ("Component", "Implementation"),
        [
            ("Frontend", "facebook wav2vec2 XLS R 300M frozen encoder"),
            ("Classifier", "Two-layer AASIST-inspired graph attention head"),
            ("Training examples", f"{training['num_train']:,}"),
            ("Validation examples", f"{training['num_val']:,}"),
            ("Training seed", training["config"]["seed"]),
            ("Public decision", "Likely genuine, inconclusive, or likely synthetic"),
            ("Score wording", "Model score, not a guaranteed probability"),
        ],
        (2.0, 4.75),
    )
    para(document, "The current head is inspired by AASIST but is not a full AASIST implementation. The interface uses cautious language and keeps the uncertain range visible instead of forcing every recording into a binary claim.")

    page(document, "Training behavior", "4  Model results")
    add_figure(document, assets["training"], "Figure 2  Historical validation EER across fifteen training epochs")
    table(
        document,
        ("Measure", "Recorded value", "Meaning"),
        [
            ("Best validation EER", f"{training['best_val_eer'] * 100:.2f}%", "Lowest historical validation operating point"),
            ("Temperature", f"{training['temperature']:.3f}", "Post-training score scaling parameter"),
            ("ECE before", f"{training['ece_before']:.4f}", "Historical calibration diagnostic"),
            ("ECE after", f"{training['ece_after']:.4f}", "Did not improve after scaling"),
        ],
        (2.0, 1.45, 3.25),
        (1,),
    )
    para(document, "The calibration result is retained because it prevents a misleading claim: temperature scaling did not make the historical score better calibrated on this measure.")

    page(document, "Dataset lineage and evidence boundary", "5  Evaluation protocol")
    para(document, "The historical v1 split contains disjoint clip identifiers but substantial overlap in source-family proxies across train, validation, and test. The reported clean and robustness numbers remain useful for regression comparison and system diagnostics, but they do not establish unseen-speaker or unseen-generator generalization.")
    table(
        document,
        ("Evidence", "Use in this report", "Restriction"),
        [
            ("Historical frozen test", "Model and robustness diagnostics", "Known group overlap"),
            ("IndicSynth", "External fake-sample recall check", "No real controls"),
            ("Long-call acceptance", "Feature workflow check", "Five constructed calls"),
            ("Conversation fixture", "Regression protection", "Sixteen transparent cases"),
            ("Automated tests", "Software correctness", "Not model generalization"),
        ],
        (2.0, 2.3, 2.4),
    )
    para(document, "A reportable v2 result still requires a locked group-safe split with trustworthy speaker, source, session, or generator lineage. The repository includes the exporter, split builder, and audit needed for that future run.")

    page(document, "Final interface design", "6  User experience")
    para(document, "The final interface presents Voice Guard as one coherent safety dashboard. A compact header, animated audio scan, four capability cards, and a full-width mode switch explain the product before the user uploads a file.")
    screenshot = Path("/tmp/voice_guard_ui_desktop.png")
    if screenshot.exists():
        add_figure(document, screenshot, "Figure 3  Verified desktop rendering of the final Voice Guard dashboard", 6.75)
    table(
        document,
        ("Design change", "User benefit"),
        [
            ("Full-width mode switch", "Quick Clip and Long Call are immediately distinct"),
            ("Capability overview", "The complete project scope is visible without scrolling through results"),
            ("Guided workspace", "Upload limits and review steps stay beside the action"),
            ("Tabbed evidence", "Timeline, conversation, resilience, and exports remain easy to scan"),
            ("Responsive layout", "Cards and the hero collapse for smaller screens"),
        ],
        (2.25, 4.45),
    )

    page(document, "Quick clip interface flow", "7  User flow")
    add_figure(document, assets["quick_flow"], "Figure 4  Quick clip analysis flow")
    para(document, "The primary result appears before secondary analysis. The user first reads the three-way verdict, model score, safety action, and technical disclosure. Two tabs then offer transmission resilience testing and the PDF evidence report.")
    bullets(document, [
        "Accepted formats are WAV, MP3, FLAC, OGG, and M4A.",
        "The public policy limits the decoded recording to one through thirty seconds and the encoded file to 25 MB.",
        "The score display includes both a ring and a genuine-to-synthetic scale.",
        "The result remains bound to the selected file hash.",
    ])

    page(document, "Post prediction guidance and reporting", "8  User safety")
    para(document, "Every Quick Clip result now includes a plain-language What to do next section. The first instruction changes with the verdict. A likely synthetic result tells the user to stop and avoid acting. An inconclusive result tells the user to pause the request. A likely genuine result retains normal safeguards because acoustic screening does not verify identity or intent.")
    add_figure(document, assets["guidance_flow"], "Figure 5  Safety actions presented after a prediction")
    table(
        document,
        ("Situation", "Recommended route", "Information to retain"),
        [
            ("Suspicious call, SMS, or WhatsApp message with no loss", "Sanchar Saathi and Chakshu", "Original message or audio, sender, date, and time"),
            ("Money sent or cybercrime victim", "Call 1930, contact the bank or payment provider, and file at cybercrime.gov.in", "Transaction ID, amount, account, screenshots, and original communication"),
            ("Immediate physical danger", "Call 112 or local police", "Location and current safety information"),
        ],
        (2.25, 2.55, 1.9),
    )
    para(document, "The interface links to the Government of India National Cyber Crime Reporting Portal and the Department of Telecommunications Sanchar Saathi portal. The reporting paths were checked against official guidance on 9 December 2026.")
    para(document, "The user may attach the Voice Guard automated analysis PDF to a complaint together with the original recording and other records. The interface explicitly labels that PDF as a screening result, not proof of identity, fraud, or deception. It also warns the user not to confront or publicly accuse someone based only on the model output.")
    para(document, "The guidance is available in English, Hindi, Tamil, and Kannada. Automated tests cover all three verdicts in every interface language, the fallback for an unknown verdict, the official reporting destinations, and the distinction between screening and proof.")

    page(document, "Long call interface flow", "9  User flow")
    add_figure(document, assets["call_flow"], "Figure 6  Long call evidence flow")
    para(document, "The long-call screen now separates evidence into three tabs. Voice Timeline contains the window chart and flagged ranges. Conversation contains ASR, cue analysis, and anonymous speaker summaries. Exports contains the window CSV and PDF report.")
    call_screen = Path("/tmp/voice_guard_ui_call.png")
    if call_screen.exists():
        add_figure(document, call_screen, "Figure 7  Verified long-call upload workspace", 6.45)

    page(document, "Input safety and result integrity", "10  Product safeguards")
    table(
        document,
        ("Control", "Behavior"),
        [
            ("Encoded size", "Rejects oversized uploads before inference"),
            ("Decoded duration", "Applies separate quick-clip and call duration policies"),
            ("Signal validity", "Rejects empty, silent, non-finite, and insufficiently active audio"),
            ("Result binding", "Clears old state when the selected audio hash changes"),
            ("Language handling", "Does not claim automatic language identification"),
            ("Error handling", "Shows safe public messages and retains technical logs privately"),
        ],
        (2.05, 4.65),
    )
    para(document, "These controls address a common demo failure mode: a polished interface can otherwise display a previous result after a different file is selected. Voice Guard prevents that state mismatch.")

    page(document, "Transmission robustness feature", "11  Feature implementation")
    para(document, "The Quick Clip workflow can create three in-memory variants of the selected audio and score each with the same checkpoint and thresholds. It reports the score change and whether the three-way verdict changes.")
    table(
        document,
        ("Condition", "Simulation", "Purpose"),
        [
            ("Opus 16 kbps", "VoIP-oriented lossy compression", "Messaging and internet-call behavior"),
            ("G.711 A-law", "8 kHz telephone codec", "Traditional telephony behavior"),
            ("Telephone PCM", "8 kHz band-limited linear PCM", "Bandwidth and resampling behavior"),
        ],
        (1.65, 2.65, 2.4),
    )
    para(document, "This feature is a diagnostic comparison. It does not mean the model was retrained with codec augmentation or proven robust under every transmission path.")

    page(document, "Historical robustness results", "12  Measured results")
    add_figure(document, assets["robustness"], "Figure 8  EER increases under Opus and 10 dB MUSAN noise")
    table(
        document,
        ("Condition", "Clips", "EER", "ROC AUC"),
        [
            ("Clean", "3,111", f"{robustness['clean']['eer_percent']:.2f}%", f"{robustness['clean']['roc_auc']:.4f}"),
            ("Opus 16 kbps", f"{robustness['opus_16kbps']['test_clips']:,}", f"{robustness['opus_16kbps']['eer_percent']:.2f}%", f"{robustness['opus_16kbps']['roc_auc']:.4f}"),
            ("MUSAN 10 dB", f"{robustness['musan_10db']['test_clips']:,}", f"{robustness['musan_10db']['eer_percent']:.2f}%", f"{robustness['musan_10db']['roc_auc']:.4f}"),
        ],
        (2.0, 1.2, 1.4, 1.5),
        (1, 2, 3),
    )
    para(document, "Opus caused a moderate EER increase, while additive 10 dB noise caused a large degradation. Noise and channel diversity therefore remain the clearest model-improvement priority after project closure.")

    page(document, "Threshold orientation correction", "13  Evaluation correction")
    para(document, threshold["finding"])
    clean_points = threshold["datasets"][0]["operating_points"]
    table(
        document,
        ("Operating point", "Fake-logit threshold", "Clean accuracy", "Purpose"),
        [
            ("Raw logit zero", "0.000", f"{clean_points['raw_logit_zero']['accuracy']:.2%}", "Neutral logit reference"),
            ("Historical wrong sign", f"{clean_points['historical_wrong_sign']['fake_logit_threshold']:.3f}", f"{clean_points['historical_wrong_sign']['accuracy']:.2%}", "Retained only to document the bug"),
            ("Correct validation orientation", f"{clean_points['validation_eer_correct_orientation']['fake_logit_threshold']:.3f}", f"{clean_points['validation_eer_correct_orientation']['accuracy']:.2%}", "Validation-derived consistency check"),
        ],
        (2.25, 1.45, 1.35, 1.65),
        (1, 2),
    )
    para(document, "The corrected threshold is not selected because it gives the best test accuracy. It is reported because the validation bonafide-score threshold must be negated before use in fake-logit space.")

    page(document, "Long call analysis", "14  Feature implementation")
    para(document, "Long Call Analysis accepts recordings from thirty seconds to fifteen minutes. It finds speech-active regions, scores overlapping six-second windows with a three-second hop, preserves original timestamps, and merges adjacent flagged windows into review ranges.")
    table(
        document,
        ("Output", "Reviewer use"),
        [
            ("Summary metrics", "Speech duration, window count, flagged share, and highest score"),
            ("Timeline", "Locate score changes through the call"),
            ("Flagged ranges", "Jump to the most review-worthy intervals"),
            ("Window CSV", "Audit or plot every window externally"),
            ("PDF report", "Share the result and limitations"),
        ],
        (2.1, 4.6),
    )
    para(document, "A fifteen-minute stress run completed 300 windows in 75.62 seconds with approximately 2.10 GiB maximum resident memory in the recorded acceptance environment.")

    page(document, "Long call acceptance results", "15  Measured results")
    add_figure(document, assets["long_call"], "Figure 9  Boundary localization passed two of five constructed calls")
    table(
        document,
        ("Acceptance measure", "Result", "Interpretation"),
        [
            ("Spliced calls", "5", "Assamese, Bengali, and Bodo"),
            ("Boundary within six seconds", "2 of 5", "Localization target remains incomplete"),
            ("All-real controls", "5", "No flagged windows in this small controlled set"),
            ("Maximum all-real flagged share", "0%", "Feature acceptance evidence only"),
        ],
        (2.45, 1.25, 3.0),
        (1,),
    )
    para(document, "The correct presentation claim is that long-call analysis operates end to end and kept five controlled all-real calls clean. It did not reliably localize every synthetic interval boundary.")

    page(document, "Conversation and speaker-aware analysis", "16  Feature implementation")
    para(document, "The conversation workflow transcribes the call with multilingual Whisper, retains timestamped segments, screens configured cue phrases, and reports tone separately from risk. A lightweight offline acoustic clusterer assigns anonymous Speaker A and Speaker B labels before the same cue analysis runs per speaker.")
    table(
        document,
        ("Evidence layer", "Implemented behavior", "Claim boundary"),
        [
            ("Tone", "Positive, negative, mixed, or neutral or unknown", "Lexical phrases only"),
            ("Risk", "Low, Medium, or High from distinct cue categories", "Review aid, not fraud classification"),
            ("Cue categories", "Urgency, secrecy, money, credentials, authority, pressure", "Configured vocabulary"),
            ("Speaker labels", "Anonymous acoustic clusters", "No identity recognition"),
            ("Transcript fallback", "Timestamped UTF-8 CSV", "Supports offline or corrected transcripts"),
        ],
        (1.55, 2.85, 2.3),
    )
    para(document, "Unicode normalization preserves letters, numbers, vowel signs, viramas, and combining marks. Each segment contributes at most one hit per cue category, preventing synonymous variants from double counting one request.")

    page(document, "Conversation acceptance suite", "17  Measured results")
    add_figure(document, assets["validation"], "Figure 10  Results on the checked-in sixteen-case regression fixture")
    table(
        document,
        ("Language", "Cases", "Risk accuracy", "Category F1", "Benign FPR"),
        [
            (language, metrics["cases"], f"{metrics['risk_accuracy']:.0%}", f"{metrics['category_f1']:.0%}", f"{metrics['false_positive_rate']:.0%}")
            for language, metrics in conversation["by_language"].items()
        ],
        (1.55, 0.8, 1.4, 1.25, 1.25),
        (1, 2, 3, 4),
    )
    para(document, "All sixteen transparent English, Hindi, Tamil, and Kannada cases match the expected risk and category labels. This proves that known regressions remain fixed. It does not estimate population accuracy or false-positive rate.")

    page(document, "Emotion diagnostic", "18  Supporting analysis")
    para(document, "The historical frozen-test predictions include 979 rows with one of six emotion labels. Per-emotion EER was computed with 1,000 bootstrap iterations as a diagnostic slice.")
    table(
        document,
        ("Emotion", "Clips", "EER", "95 percent interval"),
        [
            (row["emotion"], row["clips"], f"{row['eer']:.2%}", f"{row['eer_ci95_low']:.2%} to {row['eer_ci95_high']:.2%}")
            for row in emotion["results"]
        ],
        (1.55, 0.9, 1.2, 2.6),
        (1, 2, 3),
    )
    para(document, "These values are not final publication evidence because the underlying historical split has known group overlap. The analysis remains useful as a reproducible method and a baseline for the future group-safe evaluation.")

    page(document, "Software verification and reproducibility", "19  Engineering quality")
    table(
        document,
        ("Verification area", "Coverage"),
        [
            ("Audio policy", "Size, duration, silence, activity, and finite-signal checks"),
            ("Decision policy", "Three-way thresholds and stable score conversion"),
            ("Codec comparison", "Success, failure, deltas, and verdict changes"),
            ("Long calls", "Windowing, progress, range merge, CSV, and acceptance helpers"),
            ("Conversation", "Unicode normalization, cue counts, tone, and risk"),
            ("Speaker flow", "Clustering, alignment, per-speaker isolation, and orchestration"),
            ("Reports", "Single-clip and long-call evidence generation"),
            ("User guidance", "Verdict paths, four languages, reporting routes, and proof disclaimer"),
            ("Current automated suite", "79 tests passed after the post-prediction guidance release"),
        ],
        (2.35, 4.35),
    )
    para(document, "The final release reruns the complete automated suite after the interface changes. The report builder is also checked into the repository so this document can be regenerated from the recorded JSON evidence.")

    page(document, "Project closure status", "20  Final assessment")
    table(
        document,
        ("Area", "Status", "Closure statement"),
        [
            ("Short-clip detection", "Complete", "Runnable UI, evidence report, cautious result"),
            ("Codec comparison", "Complete", "Three transmission conditions"),
            ("Long-call workflow", "Complete", "Timeline, ranges, CSV, PDF"),
            ("Conversation workflow", "Complete", "ASR, risk, tone, cues, speakers"),
            ("Multilingual regression", "Complete", "Four-language checked-in fixture"),
            ("User guidance", "Complete", "Verdict-aware actions and official India reporting routes"),
            ("Interface", "Complete", "Polished mode-based dashboard and evidence tabs"),
            ("Production validation", "Outside closure", "Independent natural-call corpus still required"),
        ],
        (1.75, 1.35, 3.6),
        (1,),
    )
    para(document, "Project conclusion. Voice Guard is ready to close as a complete research demonstration and presentation project. The remaining items are deployment and research-validation extensions rather than unfinished product workflows.", "Project conclusion.")

    page(document, "Work after project closure", "21  Next implementation")
    para(document, "If the project continues, the next implementation should be a locked natural-call evaluation pack rather than another interface feature. It should reuse the existing evaluators and add the evidence required for stronger model claims.")
    table(
        document,
        ("Priority", "Work item", "Acceptance evidence"),
        [
            ("1", "Collect independently labelled natural calls", "Real and synthetic controls by language and channel"),
            ("2", "Freeze a group-safe split", "No speaker, source, prompt, or generator overlap"),
            ("3", "Measure diarization on human turn labels", "DER and JER including overlapping speech"),
            ("4", "Retrain for noise and channel diversity", "Clean, Opus, noise, replay, and unseen-generator results"),
            ("5", "Complete deployment review", "Concurrency, retention, access, monitoring, and incident process"),
        ],
        (0.75, 3.05, 2.9),
        (0,),
    )
    para(document, "No patent claim is made in this report. Novelty review, claim drafting, and prior-art analysis remain separate legal and research activities.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT)


if __name__ == "__main__":
    build()
