"""Voice Guard Streamlit application.

Every analysis is bound to the SHA-256 hash of the selected upload. Replacing
the file clears the previous result and report before the page is rendered.
"""

from __future__ import annotations

import hashlib
import html
import logging
from pathlib import Path

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import streamlit as st

import call_analysis
import codec_robustness
import conversation_analysis
import evidence_report
import i18n
import speech_transcription
import ui_kit
import user_guidance
from i18n import t


LOGGER = logging.getLogger("voice_guard.app")
MODEL_IMPORT_ERROR: Exception | None = None

try:
    import model_pipeline as mp
except Exception as exc:  # noqa: BLE001 - replaced with a safe public message
    mp = None
    MODEL_IMPORT_ERROR = exc
    LOGGER.exception("Model pipeline import failed")


st.set_page_config(
    page_title="Voice Guard · AI voice analysis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{ui_kit.BASE_STYLES}</style>", unsafe_allow_html=True)

for key, default in {
    "ui_language": "English",
    "selected_audio_hash": None,
    "result": None,
    "result_hash": None,
    "result_error": None,
    "audio_filename": None,
    "robustness_report": None,
    "robustness_hash": None,
    "robustness_error": None,
    "call_selected_hash": None,
    "call_result": None,
    "call_result_hash": None,
    "call_result_error": None,
    "call_audio_filename": None,
    "call_conversation_result": None,
    "call_conversation_hash": None,
    "call_conversation_error": None,
}.items():
    st.session_state.setdefault(key, default)


ACCEPTED_TYPES = ["wav", "mp3", "flac", "ogg", "m4a"]


def current_lang() -> str:
    return st.session_state.get("ui_language", "English")


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def clear_analysis_result() -> None:
    st.session_state.result = None
    st.session_state.result_hash = None
    st.session_state.result_error = None
    st.session_state.audio_filename = None
    st.session_state.robustness_report = None
    st.session_state.robustness_hash = None
    st.session_state.robustness_error = None


def sync_selected_upload(audio_bytes: bytes | None) -> str | None:
    selected_hash = hashlib.sha256(audio_bytes).hexdigest() if audio_bytes else None
    if selected_hash != st.session_state.selected_audio_hash:
        st.session_state.selected_audio_hash = selected_hash
        clear_analysis_result()
    return selected_hash


def run_analysis(audio_bytes: bytes):
    if MODEL_IMPORT_ERROR is not None or mp is None:
        raise RuntimeError("model_unavailable")
    return mp.analyze_bytes(audio_bytes)


def run_robustness_analysis(audio_bytes: bytes, original_result):
    if MODEL_IMPORT_ERROR is not None or mp is None:
        raise RuntimeError("model_unavailable")
    return codec_robustness.analyze_codec_robustness(
        audio_bytes,
        mp.analyze_bytes,
        original_result=original_result,
    )


def safe_error_message(exc: Exception, lang: str) -> str:
    if isinstance(exc, codec_robustness.CodecRobustnessError):
        return str(exc)
    if mp is not None and isinstance(exc, mp.AudioValidationError):
        return str(exc)
    if isinstance(exc, ValueError) and str(exc).startswith("Unsupported language hint"):
        return str(exc)
    LOGGER.exception("Audio analysis failed", exc_info=exc)
    return t("analysis_failed_body", lang)


def render_header(lang: str) -> None:
    brand_col, language_col = st.columns([5.3, 1.15], gap="medium")
    with brand_col:
        st.markdown(
            f"""
            <div class="vg-topbar">
              <div>
                <div class="vg-brand">
                  <span class="vg-brand-mark" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                      <path d="M12 3 19 6v5c0 4.6-2.7 8.2-7 10-4.3-1.8-7-5.4-7-10V6l7-3Z"/>
                      <path d="M8.3 12h1.4l1-2.3 2.1 5 1.1-2.7h1.8"/>
                    </svg>
                  </span>
                  <span>{html.escape(t('app_title', lang))}</span>
                </div>
                <div class="vg-status"><span class="vg-status-dot"></span>{html.escape(t('nav_status', lang))}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with language_col:
        st.selectbox(
            t("interface_language_label", lang),
            i18n.LANGUAGES,
            key="ui_language",
            label_visibility="collapsed",
        )


def render_hero(lang: str) -> None:
    chips = "".join(
        f'<span class="vg-chip">{html.escape(label)}</span>'
        for label in (
            t("chip_formats", lang),
            t("chip_languages", lang),
            t("chip_cautious", lang),
        )
    )
    st.markdown(
        f"""
        <section class="vg-hero">
          <div class="vg-hero-content">
            <div class="vg-eyebrow">{html.escape(t('hero_eyebrow', lang))}</div>
            <h1>{html.escape(t('hero_title_main', lang))} <span>{html.escape(t('hero_title_accent', lang))}</span></h1>
            <p class="vg-hero-copy">{html.escape(t('hero_body', lang))}</p>
            <div class="vg-chips">{chips}</div>
          </div>
          <div class="vg-hero-visual" aria-hidden="true">
            <div class="vg-radar-ring ring-one"></div>
            <div class="vg-radar-ring ring-two"></div>
            <div class="vg-radar-core">
              <svg viewBox="0 0 180 80" role="presentation">
                <path d="M4 42h12l6-17 10 35 10-45 11 53 10-36 9 20 9-31 11 43 10-28 8 12h12l8-24 10 36 8-18h18"/>
              </svg>
            </div>
            <div class="vg-scan-pill"><span></span> Audio screening ready</div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_capability_overview() -> None:
    cards = (
        ("01", "Voice authenticity", "Three-way synthetic speech screening"),
        ("02", "Channel resilience", "Opus and telephone condition comparison"),
        ("03", "Long-call timeline", "Window-level review for calls up to 15 minutes"),
        ("04", "Conversation intelligence", "Multilingual cues and anonymous speakers"),
    )
    content = "".join(
        '<div class="vg-capability-card">'
        f"<span>{index}</span><strong>{html.escape(title)}</strong>"
        f"<p>{html.escape(body)}</p></div>"
        for index, title, body in cards
    )
    st.markdown(
        f'<section class="vg-capability-grid">{content}</section>',
        unsafe_allow_html=True,
    )


def render_mode_intro(mode: str, lang: str) -> None:
    if mode == "call":
        eyebrow = "DEEP CALL REVIEW"
        title = t("call_analysis_mode", lang)
        body = (
            "Analyze the synthetic-voice timeline first, then add transcription, "
            "conversation risk, and anonymous speaker evidence."
        )
        badge = "30 sec to 15 min"
    else:
        eyebrow = "FAST AUTHENTICITY CHECK"
        title = t("single_clip_mode", lang)
        body = (
            "Get a clear three-way result, compare transmission conditions, "
            "and download a shareable evidence report."
        )
        badge = "1 to 30 sec"
    st.markdown(
        f"""
        <section class="vg-mode-intro">
          <div><span>{html.escape(eyebrow)}</span><h2>{html.escape(title)}</h2><p>{html.escape(body)}</p></div>
          <strong>{html.escape(badge)}</strong>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_process_card(lang: str, call_mode: bool = False) -> None:
    steps = (
        ("01", t("step_one_title", lang), t("step_one_body", lang)),
        ("02", t("step_two_title", lang), t("step_two_body", lang)),
        ("03", t("step_three_title", lang), t("step_three_body", lang)),
    )
    steps_html = "".join(
        (
            '<div class="vg-step">'
            f'<span class="vg-step-index">{index}</span>'
            f'<div><strong>{html.escape(title)}</strong><p>{html.escape(body)}</p></div>'
            "</div>"
        )
        for index, title, body in steps
    )
    privacy_note = (
        "Your recording stays inside the current app session. Avoid confidential "
        "calls on a public demo URL."
        if call_mode
        else t("session_note", lang)
    )
    st.markdown(
        f"""
        <aside class="vg-process-card">
          <h3>{html.escape(t('process_title', lang))}</h3>
          <p class="vg-process-intro">{html.escape(t('process_intro', lang))}</p>
          {steps_html}
          <div class="vg-privacy-strip">◈&nbsp; {html.escape(privacy_note)}</div>
        </aside>
        """,
        unsafe_allow_html=True,
    )


def render_result(result, lang: str) -> None:
    p_fake = min(1.0, max(0.0, float(result.metadata.get("p_fake_calibrated", 0.5))))
    score_value = p_fake * 100
    score_pct = f"{score_value:.1f}%"
    raw_duration = result.metadata.get("duration_seconds")
    duration = f"{float(raw_duration):.1f}" if raw_duration is not None else "—"

    if result.verdict == "real":
        css_kind = "real"
        title_key, body_key = "verdict_real_title", "verdict_real_body"
    elif result.verdict == "fake":
        css_kind = "fake"
        title_key, body_key = "verdict_fake_title", "verdict_fake_body"
    else:
        css_kind = "uncertain"
        title_key, body_key = "verdict_uncertain_title", "verdict_uncertain_body"

    st.markdown(
        f"""
        <section class="vg-result-shell {css_kind}">
          <div>
            <div class="vg-result-label">{html.escape(t('result_label', lang))}</div>
            <h2>{html.escape(t(title_key, lang))}</h2>
            <p>{html.escape(t(body_key, lang))}</p>
            <p class="vg-score-note">{html.escape(t('score_explanation', lang))}</p>
          </div>
          <div class="vg-score-ring" style="--score:{score_value:.3f}">
            <div class="vg-score-ring-inner">
              <strong>{score_pct}</strong>
              <span>{html.escape(t('score_ring_label', lang))}</span>
            </div>
          </div>
        </section>
        <div class="vg-scale-card">
          <div class="vg-scale-track">
            <span class="vg-scale-marker" style="--score:{score_value:.3f}"></span>
          </div>
          <div class="vg-scale-labels">
            <span>{html.escape(t('likely_genuine_end', lang))}</span>
            <span>{html.escape(t('likely_synthetic_end', lang))}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    guidance_col, transparency_col = st.columns(2, gap="medium")
    with guidance_col:
        st.markdown(
            ui_kit.alert_card(
                "warning",
                html.escape(t("safety_action_title", lang)),
                f"<p>{html.escape(t('safety_action_body', lang))}</p>",
            ),
            unsafe_allow_html=True,
        )
    with transparency_col:
        st.markdown(
            f"""
            <div class="vg-info-card">
              <div class="vg-info-icon">◎</div>
              <h4>{html.escape(t('transparency_title', lang))}</h4>
              <p>{html.escape(t('transparency_body', lang))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(t("permanent_disclaimer", lang))
    with st.expander(t("technical_details", lang)):
        details_left, details_right = st.columns(2)
        with details_left:
            st.write(f"**{t('ai_likelihood_score', lang)}:** {score_pct}")
            st.write(f"**{t('duration_label', lang)}:** {duration}s")
            st.write(f"**{t('raw_score_label', lang)}:** {result.raw_score:.4f}")
        with details_right:
            st.write(
                f"**{t('sample_rate_label', lang)}:** "
                f"{result.metadata.get('sample_rate_in', '—')} Hz"
            )
            st.write(
                f"**{t('policy_label', lang)}:** "
                f"`{result.metadata.get('decision_policy_id', 'unknown')}`"
            )
            st.write(f"**SHA-256:** `{result.audio_hash}`")
        quality = result.metadata.get("audio_quality", {})
        if quality.get("quality_warning"):
            st.warning(t("quality_warning_clipping", lang))


def render_next_steps(verdict: str, lang: str) -> None:
    """Render verdict-aware safety and official reporting guidance."""
    plan = user_guidance.get_guidance_plan(verdict, lang)
    css_kind = {
        "real": "safe",
        "fake": "alert",
        "uncertain": "caution",
    }[plan.verdict]
    steps_html = "".join(
        """
        <article class="vg-guidance-step">
          <span>{number}</span>
          <div><h4>{title}</h4><p>{body}</p></div>
        </article>
        """.format(
            number=index,
            title=html.escape(step.title),
            body=html.escape(step.body),
        )
        for index, step in enumerate(plan.steps, start=1)
    )
    st.markdown(
        f"""
        <section class="vg-guidance-shell {css_kind}">
          <div class="vg-guidance-heading">
            <div class="vg-section-kicker">{html.escape(plan.eyebrow)}</div>
            <h2>{html.escape(plan.title)}</h2>
            <p>{html.escape(plan.intro)}</p>
          </div>
          <div class="vg-guidance-steps">{steps_html}</div>
          <div class="vg-evidence-strip">
            <div class="vg-evidence-icon">⇩</div>
            <div>
              <h4>{html.escape(plan.evidence_title)}</h4>
              <p>{html.escape(plan.evidence_body)}</p>
            </div>
          </div>
          <div class="vg-report-actions">
            <a href="{user_guidance.SANCHAR_SAATHI_URL}" target="_blank" rel="noopener noreferrer">◉&nbsp; {html.escape(plan.suspected_report_label)}</a>
            <a href="{user_guidance.CYBERCRIME_URL}" target="_blank" rel="noopener noreferrer">↗&nbsp; {html.escape(plan.victim_report_label)}</a>
            <a class="urgent" href="tel:{user_guidance.FINANCIAL_FRAUD_HELPLINE}">☎&nbsp; {html.escape(plan.call_label)}</a>
          </div>
          <p class="vg-guidance-caution">ⓘ&nbsp; {html.escape(plan.caution)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_robustness_report(report, lang: str) -> None:
    """Render a compact original-versus-channel comparison."""
    rows = []
    for condition in report.conditions:
        if condition.succeeded:
            delta = condition.delta_p_fake or 0.0
            rows.append(
                {
                    t("robustness_condition", lang): condition.label,
                    t("robustness_score", lang): f"{condition.p_fake * 100:.1f}%",
                    t("robustness_change", lang): (
                        "—" if condition.condition_id == "original"
                        else f"{delta * 100:+.1f} pp"
                    ),
                    t("robustness_verdict", lang): condition.verdict.title(),
                    t("robustness_stability", lang): (
                        t("robustness_changed", lang)
                        if condition.verdict_changed
                        else t("robustness_unchanged", lang)
                    ),
                }
            )
        else:
            rows.append(
                {
                    t("robustness_condition", lang): condition.label,
                    t("robustness_score", lang): "—",
                    t("robustness_change", lang): "—",
                    t("robustness_verdict", lang): t("robustness_failed", lang),
                    t("robustness_stability", lang): "—",
                }
            )

    panel = st.container(border=True)
    with panel:
        st.markdown(f"### {t('robustness_title', lang)}")
        st.caption(t("robustness_body", lang))
        st.dataframe(rows, hide_index=True, use_container_width=True)

        if report.transformed_success_count == 0:
            st.warning(t("robustness_no_comparisons", lang))
        elif report.verdict_change_count:
            st.warning(
                t("robustness_summary_changed", lang).format(
                    count=report.verdict_change_count,
                    total=report.transformed_success_count,
                )
            )
        else:
            st.success(t("robustness_summary_stable", lang))

        st.caption(
            t("robustness_max_change", lang).format(
                value=report.max_absolute_delta * 100
            )
        )
        if report.failed_conditions:
            failed = ", ".join(condition.label for condition in report.failed_conditions)
            st.warning(t("robustness_partial_failure", lang).format(conditions=failed))
        st.caption(t("robustness_limit", lang))


def render_report_download(result, filename: str, lang: str) -> None:
    try:
        report_pdf = evidence_report.generate_analysis_report(result, filename)
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("PDF report generation failed", exc_info=exc)
        st.warning(t("pdf_error", lang))
        return

    safe_stem = "".join(
        char for char in Path(filename).stem if char.isalnum() or char in "-_"
    )[:60] or "audio"
    report_panel = st.container(border=True)
    with report_panel:
        st.markdown(
            f'<div class="vg-section-kicker">{html.escape(t("pdf_heading", lang))}</div>',
            unsafe_allow_html=True,
        )
        st.caption(t("pdf_body", lang))
        st.download_button(
            label=t("pdf_button", lang),
            data=report_pdf,
            file_name=f"voice_guard_{safe_stem}_analysis.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def format_call_time(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def render_conversation_report(
    conversation_report,
    transcript_segments,
    source_label: str,
    model_id: str | None = None,
    speaker_analysis=None,
    speaker_analysis_error: str | None = None,
) -> None:
    details = source_label if model_id is None else f"{source_label} · {model_id}"
    st.caption(details)
    cue_columns = st.columns(4)
    cue_columns[0].metric("Transcript segments", conversation_report.segments)
    cue_columns[1].metric("Lexical tone", conversation_report.tone)
    cue_columns[2].metric("Conversation risk", conversation_report.risk_level)
    cue_columns[3].metric("Cue hits", len(conversation_report.cue_hits))
    if conversation_report.risk_level == "High":
        st.warning(
            "High conversation risk: three or more distinct manipulation-cue "
            "categories were found. Review the highlighted transcript segments."
        )
    with st.expander("Review generated transcript", expanded=False):
        speaker_by_interval = {}
        if speaker_analysis is not None:
            speaker_by_interval = {
                (segment.start_seconds, segment.end_seconds, segment.text): segment
                for segment in speaker_analysis.segments
            }
        st.dataframe(
            [
                {
                    "start": format_call_time(segment.start_seconds),
                    "end": format_call_time(segment.end_seconds),
                    "speaker": (
                        speaker_by_interval[
                            (segment.start_seconds, segment.end_seconds, segment.text)
                        ].speaker_label
                        if (
                            segment.start_seconds,
                            segment.end_seconds,
                            segment.text,
                        )
                        in speaker_by_interval
                        else "—"
                    ),
                    "text": segment.text,
                }
                for segment in transcript_segments
            ],
            use_container_width=True,
            hide_index=True,
        )
    if conversation_report.category_counts:
        st.dataframe(
            [
                {"category": category, "hits": count}
                for category, count in conversation_report.category_counts.items()
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(
            [
                {
                    "time": format_call_time(hit.start_seconds),
                    "category": hit.category,
                    "matched phrase": hit.matched_phrase,
                    "transcript": hit.text,
                }
                for hit in conversation_report.cue_hits
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "No configured urgency, secrecy, payment, credential, authority, "
            "or pressure phrases were found."
        )
    if speaker_analysis is not None:
        st.markdown("#### Speaker-aware review")
        st.caption(
            "Anonymous acoustic clusters only—Speaker A/B are not identities. "
            f"Backend: {speaker_analysis.backend_id}."
        )
        st.dataframe(
            [
                {
                    "speaker": summary.speaker_label,
                    "segments": summary.segment_count,
                    "speaking time": format_call_time(summary.speaking_seconds),
                    "tone": summary.conversation.tone,
                    "risk": summary.conversation.risk_level,
                    "cue categories": (
                        ", ".join(summary.conversation.category_counts) or "none"
                    ),
                }
                for summary in speaker_analysis.speakers
            ],
            use_container_width=True,
            hide_index=True,
        )
    elif speaker_analysis_error:
        st.info(f"Speaker-aware review unavailable: {speaker_analysis_error}")


def build_call_chart_rows(report, lang: str) -> list[dict]:
    """Build timeline rows while retaining silence as visible chart gaps."""
    time_label = t("call_time_seconds", lang)
    score_label = t("call_score_column", lang)
    lower_label = t("call_lower_threshold", lang)
    upper_label = t("call_upper_threshold", lang)
    rows = []
    previous_end = None
    for score in report.window_scores:
        if previous_end is not None and score.start_seconds > previous_end + 0.01:
            rows.append(
                {
                    time_label: (previous_end + score.start_seconds) / 2,
                    score_label: float("nan"),
                    lower_label: 0.35,
                    upper_label: 0.65,
                }
            )
        rows.append(
            {
                time_label: (score.start_seconds + score.end_seconds) / 2,
                score_label: score.p_fake,
                lower_label: 0.35,
                upper_label: 0.65,
            }
        )
        previous_end = max(previous_end or 0.0, score.end_seconds)
    return rows


def render_call_timeline(report, lang: str, pd) -> None:
    st.markdown("### Synthetic voice timeline")
    st.caption(
        "Review how the AI-likelihood score changes through the call. Gaps show "
        "periods without enough speech for a window score."
    )
    time_label = t("call_time_seconds", lang)
    chart_data = pd.DataFrame(build_call_chart_rows(report, lang)).set_index(time_label)
    st.line_chart(chart_data)
    st.caption(t("call_limit_note", lang))

    st.markdown(f"#### {t('call_flagged_ranges', lang)}")
    if report.flagged_ranges:
        st.dataframe(
            [
                {
                    t("call_start", lang): format_call_time(region.start_seconds),
                    t("call_end", lang): format_call_time(region.end_seconds),
                }
                for region in report.flagged_ranges
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(t("call_no_flagged", lang))


def render_call_conversation_workspace(
    report, audio_bytes: bytes, selected_hash: str
) -> None:
    st.markdown("### Conversation intelligence")
    st.caption(
        "Add multilingual transcription, manipulation-cue screening, and anonymous "
        "Speaker A/B attribution to the acoustic timeline."
    )
    run_automatic_conversation = st.button(
        "Transcribe and analyze conversation",
        type="primary",
        use_container_width=True,
        key="run_automatic_conversation",
    )
    if run_automatic_conversation:
        st.session_state.call_conversation_error = None
        try:
            with st.spinner("Transcribing, separating speakers, and analyzing cues..."):
                conversation_result = speech_transcription.analyze_audio_conversation(
                    audio_bytes
                )
            st.session_state.call_conversation_result = conversation_result
            st.session_state.call_conversation_hash = selected_hash
        except speech_transcription.TranscriptionError as exc:
            st.session_state.call_conversation_result = None
            st.session_state.call_conversation_hash = None
            st.session_state.call_conversation_error = str(exc)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Automatic conversation analysis failed", exc_info=exc)
            st.session_state.call_conversation_result = None
            st.session_state.call_conversation_hash = None
            st.session_state.call_conversation_error = (
                "Automatic conversation analysis failed. Use the transcript CSV fallback."
            )

    if st.session_state.call_conversation_error:
        st.error(st.session_state.call_conversation_error)

    automatic_result = st.session_state.call_conversation_result
    if (
        automatic_result is not None
        and st.session_state.call_conversation_hash == selected_hash
    ):
        render_conversation_report(
            automatic_result.conversation,
            automatic_result.transcription.segments,
            "Automatically generated transcript",
            automatic_result.transcription.model_id,
            automatic_result.speaker_analysis,
            automatic_result.speaker_analysis_error,
        )

    with st.expander("Use a timestamped transcript instead"):
        st.caption(
            "Upload a UTF-8 CSV with start_seconds, end_seconds, and text columns "
            "when automatic transcription is unavailable."
        )
        transcript_upload = st.file_uploader(
            "Timestamped transcript CSV",
            type=["csv"],
            key=f"call_transcript_{selected_hash}",
        )
        if transcript_upload is not None:
            try:
                transcript_segments = conversation_analysis.parse_transcript_csv(
                    transcript_upload.getvalue(),
                    call_duration_seconds=report.duration_seconds,
                )
                conversation_report = conversation_analysis.analyze_transcript(
                    transcript_segments
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                render_conversation_report(
                    conversation_report,
                    transcript_segments,
                    "Uploaded transcript",
                )


def render_call_exports(report, safe_stem: str, lang: str) -> None:
    st.markdown("### Export evidence")
    st.caption(
        "Download the window-level data for analysis or create a concise PDF for "
        "review and presentation."
    )
    csv_column, pdf_column = st.columns(2, gap="medium")
    with csv_column:
        st.download_button(
            label=t("call_csv_button", lang),
            data=call_analysis.report_to_csv_bytes(report),
            file_name=f"voice_guard_{safe_stem}_windows.csv",
            mime="text/csv",
            use_container_width=True,
        )
    try:
        call_report_pdf = evidence_report.generate_call_analysis_report(
            report,
            st.session_state.call_audio_filename or "call_recording",
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Call Analysis PDF generation failed", exc_info=exc)
        st.warning(t("pdf_error", lang))
    else:
        with pdf_column:
            st.download_button(
                label=t("pdf_button", lang),
                data=call_report_pdf,
                file_name=f"voice_guard_{safe_stem}_call_analysis.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
    st.info(
        "The exported evidence is an automated screening result. It does not prove "
        "identity, authenticity, intent, or fraud."
    )


def render_call_analysis(lang: str) -> None:
    import pandas as pd

    upload_col, process_col = st.columns([1.55, 0.85], gap="large")

    with upload_col:
        upload_panel = st.container(border=True)

        with upload_panel:
            st.markdown(
                f"""
                <div class="vg-section-kicker">{html.escape(t("workspace_kicker", lang))}</div>
                <h2 class="vg-section-title">{html.escape(t("call_analysis_mode", lang))}</h2>
                """,
                unsafe_allow_html=True,
            )

            uploaded = st.file_uploader(
                t("call_upload_label", lang),
                type=ACCEPTED_TYPES,
                help=t("call_upload_help", lang),
                key="call_audio_upload",
            )
            st.caption(t("call_upload_help", lang))

            audio_bytes = uploaded.getvalue() if uploaded is not None else None

            selected_hash = (
                hashlib.sha256(audio_bytes).hexdigest()
                if audio_bytes is not None
                else None
            )

            if selected_hash != st.session_state.call_selected_hash:
                st.session_state.call_selected_hash = selected_hash
                st.session_state.call_result = None
                st.session_state.call_result_hash = None
                st.session_state.call_result_error = None
                st.session_state.call_audio_filename = None
                st.session_state.call_conversation_result = None
                st.session_state.call_conversation_hash = None
                st.session_state.call_conversation_error = None

            if uploaded is not None and audio_bytes is not None:
                st.audio(audio_bytes)
                st.caption(
                    f"{uploaded.name} · {format_bytes(len(audio_bytes))}"
                )

            analyze = st.button(
                t("call_analyze_button", lang),
                type="primary",
                use_container_width=True,
                disabled=uploaded is None,
                key="run_call_analysis",
            )

            if analyze and audio_bytes is not None:
                st.session_state.call_result = None
                st.session_state.call_result_hash = None
                st.session_state.call_result_error = None

                progress_bar = st.progress(0.0)
                progress_status = st.empty()

                def update_progress(value: float) -> None:
                    value = min(1.0, max(0.0, float(value)))
                    progress_bar.progress(value)
                    progress_status.text(
                        f"{t('call_analyzing', lang)} {value:.0%}"
                    )

                try:
                    with st.spinner(t("call_analyzing", lang)):
                        report = call_analysis.analyze_call(
                            audio_bytes,
                            progress_callback=update_progress,
                        )

                    st.session_state.call_result = report
                    st.session_state.call_result_hash = selected_hash
                    st.session_state.call_audio_filename = uploaded.name

                    progress_bar.progress(1.0)
                    progress_status.empty()

                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception("Call analysis failed", exc_info=exc)
                    st.session_state.call_result = None
                    st.session_state.call_result_hash = None
                    st.session_state.call_result_error = safe_error_message(
                        exc, lang
                    )
                    progress_status.empty()

            if st.session_state.call_result_error:
                st.error(st.session_state.call_result_error)

    with process_col:
        render_process_card(lang, call_mode=True)

    report = st.session_state.call_result

    result_is_current = (
        report is not None
        and selected_hash is not None
        and st.session_state.call_result_hash == selected_hash
    )

    if not result_is_current:
        return

    st.divider()
    st.subheader(t("call_summary", lang))

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        t("call_speech_duration", lang),
        format_call_time(report.speech_duration_seconds),
    )

    metric_columns[1].metric(
        t("call_windows", lang),
        report.windows_analysed,
    )

    metric_columns[2].metric(
        t("call_flagged_share", lang),
        f"{report.flagged_share:.1%}",
    )

    metric_columns[3].metric(
        t("call_highest_score", lang),
        f"{report.highest_p_fake:.1%}",
    )

    st.caption(
        f"{t('call_highest_time', lang)}: "
        f"{format_call_time(report.highest_score_timestamp)}"
    )

    safe_stem = "".join(
        char for char in Path(
        st.session_state.call_audio_filename or "call_recording"
        ).stem if char.isalnum() or char in "-_"
    )[:60] or "call_recording"
    timeline_tab, conversation_tab, export_tab = st.tabs(
        ["◫  Voice timeline", "◎  Conversation", "⇩  Exports"]
    )
    with timeline_tab:
        render_call_timeline(report, lang, pd)
    with conversation_tab:
        render_call_conversation_workspace(report, audio_bytes, selected_hash)
    with export_tab:
        render_call_exports(report, safe_stem, lang)

def render_app() -> None:
    lang = current_lang()
    render_header(lang)
    render_hero(lang)
    render_capability_overview()

    mode = st.segmented_control(
        t("mode_label", lang),
        options=["single", "call"],
        format_func=lambda value: (
            f"⚡  {t('single_clip_mode', lang)}"
            if value == "single"
            else f"☎  {t('call_analysis_mode', lang)}"
        ),
        key="analysis_mode",
        default="single",
        selection_mode="single",
        width="stretch",
    )
    mode = mode or "single"
    render_mode_intro(mode, lang)

    if mode == "call":
        render_call_analysis(lang)
        st.markdown(
            f"""
            <footer class="vg-footer">
              <strong>{html.escape(t('footer_product', lang))}</strong>
              <span>{html.escape(t('privacy_note', lang))}</span>
            </footer>
            """,
            unsafe_allow_html=True,
        )
        return

    upload_col, process_col = st.columns([1.55, 0.85], gap="large")
    with upload_col:
        upload_panel = st.container(border=True)
        with upload_panel:
            st.markdown(
                f"""
                <div class="vg-section-kicker">{html.escape(t('workspace_kicker', lang))}</div>
                <h2 class="vg-section-title">{html.escape(t('how_it_works_title', lang))}</h2>
                <p class="vg-section-copy">{html.escape(t('how_it_works_body', lang))}</p>
                """,
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                t("upload_label", lang),
                type=ACCEPTED_TYPES,
                help=t("upload_help", lang),
                label_visibility="collapsed",
                key="audio_upload",
            )
            st.caption(t("upload_help", lang))
            audio_bytes = uploaded.getvalue() if uploaded is not None else None
            selected_hash = sync_selected_upload(audio_bytes)

            if uploaded is not None and audio_bytes is not None:
                st.audio(audio_bytes)
                st.markdown(
                    f"""
                    <div class="vg-file-meta">
                      <span class="vg-file-name">{html.escape(uploaded.name)}</span>
                      <span class="vg-file-size">{format_bytes(len(audio_bytes))}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            analyze = st.button(
                t("analyze_button", lang),
                type="primary",
                use_container_width=True,
                disabled=uploaded is None,
            )

            if analyze and audio_bytes is not None:
                st.session_state.result_error = None
                st.session_state.robustness_report = None
                st.session_state.robustness_hash = None
                st.session_state.robustness_error = None
                with st.spinner(t("analyzing_status", lang)):
                    try:
                        result = run_analysis(audio_bytes)
                        st.session_state.result = result
                        st.session_state.result_hash = selected_hash
                        st.session_state.audio_filename = uploaded.name
                    except Exception as exc:  # noqa: BLE001
                        clear_analysis_result()
                        st.session_state.result_error = safe_error_message(exc, lang)

            if st.session_state.result_error:
                st.markdown(
                    ui_kit.alert_card(
                        "danger",
                        html.escape(t("error_title", lang)),
                        f"<p>{html.escape(st.session_state.result_error)}</p>",
                    ),
                    unsafe_allow_html=True,
                )

    with process_col:
        render_process_card(lang)

    result_is_current = (
        st.session_state.result is not None
        and selected_hash is not None
        and st.session_state.result_hash == selected_hash
    )
    if result_is_current:
        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
        render_result(st.session_state.result, lang)
        render_next_steps(st.session_state.result.verdict, lang)
        resilience_tab, report_tab = st.tabs(
            ["◌  Transmission resilience", "⇩  Evidence report"]
        )
        with resilience_tab:
            st.markdown("### Test real-world transmission conditions")
            st.caption(
                "Compare the selected clip with Opus, G.711, and telephone-band "
                "versions using the same model and thresholds."
            )
            run_robustness = st.button(
                t("robustness_button", lang),
                type="primary",
                use_container_width=True,
                key="run_robustness",
            )
            if run_robustness and audio_bytes is not None:
                st.session_state.robustness_error = None
                with st.spinner(t("robustness_running", lang)):
                    try:
                        report = run_robustness_analysis(
                            audio_bytes,
                            st.session_state.result,
                        )
                        st.session_state.robustness_report = report
                        st.session_state.robustness_hash = selected_hash
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.exception("Robustness analysis failed", exc_info=exc)
                        st.session_state.robustness_report = None
                        st.session_state.robustness_hash = None
                        st.session_state.robustness_error = safe_error_message(
                            exc, lang
                        )

            robustness_is_current = (
                st.session_state.robustness_report is not None
                and st.session_state.robustness_hash == selected_hash
            )
            if st.session_state.robustness_error:
                st.warning(st.session_state.robustness_error)
            if robustness_is_current:
                render_robustness_report(st.session_state.robustness_report, lang)

        with report_tab:
            st.markdown("### Download the screening result")
            st.caption(
                "Create a concise PDF containing the verdict, score, decision "
                "policy, audio hash, and safety limitations."
            )
            render_report_download(
                st.session_state.result,
                st.session_state.audio_filename or "uploaded_audio",
                lang,
            )

    st.markdown(
        f"""
        <footer class="vg-footer">
          <strong>{html.escape(t('footer_product', lang))}</strong>
          <span>{html.escape(t('privacy_note', lang))}</span>
        </footer>
        """,
        unsafe_allow_html=True,
    )


render_app()
