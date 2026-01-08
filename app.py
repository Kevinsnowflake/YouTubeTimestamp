import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import streamlit as st

try:
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (
        CouldNotRetrieveTranscript,
        NoTranscriptFound,
        TranscriptsDisabled,
        VideoUnavailable,
    )

    YTA_AVAILABLE = True
except Exception:
    YTA_AVAILABLE = False


@dataclass
class TranscriptLine:
    start: float
    duration: float
    text: str


def _format_timestamp(seconds: float) -> str:
    s = max(0, int(seconds))
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def _extract_video_id(url_or_id: str) -> Optional[str]:
    s = (url_or_id or "").strip()
    if not s:
        return None

    # Direct video id
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s

    # Try URL forms
    try:
        u = urlparse(s)
    except Exception:
        return None

    host = (u.netloc or "").lower()
    path = (u.path or "").strip("/")
    qs = parse_qs(u.query or "")

    # youtu.be/<id>
    if "youtu.be" in host and path:
        cand = path.split("/")[0]
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", cand):
            return cand

    # youtube.com/watch?v=<id>
    if "youtube.com" in host or "m.youtube.com" in host:
        if "v" in qs and qs["v"]:
            cand = qs["v"][0]
            if re.fullmatch(r"[A-Za-z0-9_-]{11}", cand):
                return cand

        # youtube.com/shorts/<id>, /live/<id>, /embed/<id>
        parts = [p for p in path.split("/") if p]
        for i, p in enumerate(parts):
            if p in {"shorts", "live", "embed"} and i + 1 < len(parts):
                cand = parts[i + 1]
                if re.fullmatch(r"[A-Za-z0-9_-]{11}", cand):
                    return cand

        # Sometimes it's just /<id>
        if parts:
            cand = parts[0]
            if re.fullmatch(r"[A-Za-z0-9_-]{11}", cand):
                return cand

    return None


@st.cache_data(show_spinner=False)
def _fetch_transcripts(video_id: str) -> Dict[str, Any]:
    if not YTA_AVAILABLE:
        raise RuntimeError(
            "Missing dependency: youtube-transcript-api. Install requirements.txt."
        )

    transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)

    items = []
    # Prefer manually created over generated when both exist.
    for t in transcript_list:
        items.append(
            {
                "language": t.language,
                "language_code": t.language_code,
                "is_generated": t.is_generated,
                "is_translatable": t.is_translatable,
            }
        )

    return {"items": items}


@st.cache_data(show_spinner=False)
def _fetch_transcript_lines(video_id: str, language_code: str) -> List[TranscriptLine]:
    if not YTA_AVAILABLE:
        raise RuntimeError(
            "Missing dependency: youtube-transcript-api. Install requirements.txt."
        )

    transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
    t = transcript_list.find_transcript([language_code])
    raw = t.fetch()

    lines: List[TranscriptLine] = []
    for row in raw:
        text = (row.get("text") or "").replace("\n", " ").strip()
        if not text:
            continue
        lines.append(
            TranscriptLine(
                start=float(row.get("start", 0.0)),
                duration=float(row.get("duration", 0.0)),
                text=text,
            )
        )
    return lines


def _chunk_transcript(
    lines: List[TranscriptLine],
    chunk_seconds: int,
    min_chunk_seconds: int,
) -> List[Dict[str, Any]]:
    if not lines:
        return []

    chunks: List[Dict[str, Any]] = []
    cur_start = lines[0].start
    cur_end = lines[0].start
    cur_texts: List[str] = []

    def flush() -> None:
        nonlocal cur_start, cur_end, cur_texts
        if not cur_texts:
            return
        chunks.append(
            {
                "start": cur_start,
                "end": cur_end,
                "text": " ".join(cur_texts).strip(),
            }
        )

    for ln in lines:
        if not cur_texts:
            cur_start = ln.start
            cur_end = ln.start + ln.duration
            cur_texts = [ln.text]
            continue

        proposed_end = max(cur_end, ln.start + ln.duration)
        if (proposed_end - cur_start >= chunk_seconds) and (
            (cur_end - cur_start) >= min_chunk_seconds
        ):
            flush()
            cur_start = ln.start
            cur_end = ln.start + ln.duration
            cur_texts = [ln.text]
        else:
            cur_texts.append(ln.text)
            cur_end = proposed_end

    flush()
    return chunks


def _make_titles_simple(chunks: List[Dict[str, Any]], language_code: str) -> List[str]:
    # Best-effort keyword titles via TF-IDF for English; fallback to first sentence.
    texts = [c["text"] for c in chunks]

    if language_code.startswith("en"):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vec = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=5000,
            )
            X = vec.fit_transform(texts)
            terms = vec.get_feature_names_out()
            titles: List[str] = []
            for i in range(X.shape[0]):
                row = X.getrow(i)
                if row.nnz == 0:
                    titles.append(_first_sentence_title(texts[i]))
                    continue
                top_idx = row.toarray().ravel().argsort()[-4:][::-1]
                top_terms = [t for t in [terms[j] for j in top_idx] if t]
                title = " · ".join([t.title() for t in top_terms[:3]]).strip(" ·")
                titles.append(title or _first_sentence_title(texts[i]))
            return titles
        except Exception:
            pass

    return [_first_sentence_title(t) for t in texts]


def _first_sentence_title(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return "(Untitled)"
    # Keep it short and readable
    t = re.sub(r"\s+", " ", t)
    m = re.split(r"(?<=[.!?])\s+", t, maxsplit=1)
    title = m[0]
    if len(title) > 80:
        title = title[:77].rstrip() + "…"
    return title


def _chapters_to_markdown(chapters: List[Dict[str, Any]]) -> str:
    lines = []
    for ch in chapters:
        lines.append(f"{ch['timestamp']} {ch['title']}")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def _get_openai_key() -> Optional[str]:
    # Prefer Streamlit secrets if provided.
    try:
        v = st.secrets.get("OPENAI_API_KEY")
        if v:
            return str(v)
    except Exception:
        pass
    return os.environ.get("OPENAI_API_KEY")


def _clean_ai_title(title: str) -> str:
    t = (title or "").strip()
    t = t.strip('"\'`')
    t = re.sub(r"\s+", " ", t)
    # Remove leading timestamps like 01:23 or 1:23:45
    t = re.sub(r"^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}\s+", "", t)
    # Remove bullet prefixes
    t = re.sub(r"^[-*•]+\s+", "", t)
    if len(t) > 80:
        t = t[:77].rstrip() + "…"
    return t or "(Untitled)"


def _truncate_for_prompt(text: str, max_chars: int) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    if len(t) <= max_chars:
        return t
    return t[: max(0, max_chars - 1)].rstrip() + "…"


@st.cache_data(show_spinner=False)
def _ai_titles_openai(
    texts: List[str],
    language_code: str,
    model: str,
    max_chars_per_chunk: int,
) -> List[str]:
    key = _get_openai_key()
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY (set env var or Streamlit secrets).")

    try:
        from openai import OpenAI
    except Exception:
        raise RuntimeError(
            "Missing dependency: openai. Install requirements-ai.txt (optional)."
        )

    client = OpenAI(api_key=key)

    sys = (
        "You write concise YouTube chapter titles. "
        "Return ONLY the title text. "
        "No quotes, no timestamps, no emojis, no trailing period. "
        "Aim for <= 60 characters."
    )

    titles: List[str] = []
    for i, t in enumerate(texts):
        chunk = _truncate_for_prompt(t, max_chars=max_chars_per_chunk)
        user = (
            f"Language code: {language_code}\n\n"
            "Write a short chapter title for this transcript segment:\n"
            f"{chunk}"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=24,
        )
        out = resp.choices[0].message.content if resp.choices else ""
        titles.append(_clean_ai_title(out))

    return titles


@st.cache_data(show_spinner=False)
def _ai_titles_ollama(
    texts: List[str],
    language_code: str,
    model: str,
    base_url: str,
    max_chars_per_chunk: int,
) -> List[str]:
    base = (base_url or "http://localhost:11434").rstrip("/")
    url = f"{base}/api/generate"

    sys = (
        "You write concise YouTube chapter titles. "
        "Return ONLY the title text. "
        "No quotes, no timestamps, no emojis, no trailing period. "
        "Aim for <= 60 characters."
    )

    titles: List[str] = []
    for t in texts:
        chunk = _truncate_for_prompt(t, max_chars=max_chars_per_chunk)
        prompt = (
            f"{sys}\n\n"
            f"Language code: {language_code}\n\n"
            "Write a short chapter title for this transcript segment:\n"
            f"{chunk}\n"
        )

        body = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.3},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {base}. Is it running? ({e})"
            )

        out = payload.get("response", "")
        titles.append(_clean_ai_title(out))

    return titles


def main() -> None:
    st.set_page_config(page_title="YouTube Timestamp Generator", page_icon="⏱️", layout="wide")

    st.title("YouTube Timestamp Generator")
    st.write(
        "Paste a YouTube link (or video id). If the video has transcripts enabled, this will create chapter-like timestamps you can copy into a description."  # noqa: E501
    )

    if not YTA_AVAILABLE:
        st.error(
            "Dependency missing: `youtube-transcript-api`. Install `requirements.txt` then restart the app."
        )
        st.stop()

    url = st.text_input(
        "YouTube URL or video id",
        placeholder="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        chunk_minutes = st.slider("Chunk size (minutes)", min_value=1, max_value=10, value=2)
    with col2:
        min_chunk_seconds = st.slider(
            "Min chunk (seconds)", min_value=10, max_value=120, value=30, step=10
        )

    with col3:
        with st.expander("AI Titles (optional)"):
            use_ai = st.checkbox("Generate titles with AI", value=False)
            provider = st.selectbox("Provider", ["OpenAI", "Ollama (local)"])
            max_ai_chapters = st.slider(
                "Max chapters to title with AI",
                min_value=5,
                max_value=80,
                value=25,
                step=5,
            )
            max_chars_per_chunk = st.slider(
                "Prompt chars per chunk",
                min_value=400,
                max_value=4000,
                value=1600,
                step=200,
            )

            openai_model = "gpt-4o-mini"
            ollama_model = "llama3.1"
            ollama_url = "http://localhost:11434"

            if provider == "OpenAI":
                openai_model = st.text_input("OpenAI model", value=openai_model)
                if not _get_openai_key():
                    st.warning("Set OPENAI_API_KEY to use OpenAI mode.")
            else:
                ollama_url = st.text_input("Ollama base URL", value=ollama_url)
                ollama_model = st.text_input("Ollama model", value=ollama_model)

    if not url.strip():
        st.stop()

    video_id = _extract_video_id(url)
    if not video_id:
        st.error("Could not parse a YouTube video id from that input.")
        st.stop()

    try:
        meta = _fetch_transcripts(video_id)
    except (TranscriptsDisabled, NoTranscriptFound):
        st.error("No transcripts found for this video (disabled or unavailable).")
        st.stop()
    except (VideoUnavailable, CouldNotRetrieveTranscript):
        st.error("Video unavailable or transcript could not be retrieved.")
        st.stop()
    except Exception as e:
        st.error(f"Failed to load transcript list: {e}")
        st.stop()

    items = meta.get("items", [])
    if not items:
        st.error("No transcripts found for this video.")
        st.stop()

    # Sort: manual first, then generated
    items = sorted(items, key=lambda x: (x.get("is_generated", True), x.get("language_code", "")))
    options = [
        f"{it['language']} ({it['language_code']})" + (" — auto" if it["is_generated"] else "")
        for it in items
    ]
    selected = st.selectbox("Transcript language", options=options, index=0)
    selected_code = items[options.index(selected)]["language_code"]

    with st.spinner("Fetching transcript…"):
        try:
            lines = _fetch_transcript_lines(video_id, selected_code)
        except Exception as e:
            st.error(f"Failed to fetch transcript: {e}")
            st.stop()

    if not lines:
        st.error("Transcript was empty.")
        st.stop()

    chunk_seconds = int(chunk_minutes) * 60
    chunks = _chunk_transcript(
        lines,
        chunk_seconds=chunk_seconds,
        min_chunk_seconds=int(min_chunk_seconds),
    )

    titles = _make_titles_simple(chunks, language_code=selected_code)

    if use_ai and chunks:
        n = min(int(max_ai_chapters), len(chunks))
        target_texts = [c["text"] for c in chunks[:n]]
        try:
            with st.spinner("Generating AI chapter titles…"):
                if provider == "OpenAI":
                    ai_titles = _ai_titles_openai(
                        target_texts,
                        language_code=selected_code,
                        model=openai_model,
                        max_chars_per_chunk=int(max_chars_per_chunk),
                    )
                else:
                    ai_titles = _ai_titles_ollama(
                        target_texts,
                        language_code=selected_code,
                        model=ollama_model,
                        base_url=ollama_url,
                        max_chars_per_chunk=int(max_chars_per_chunk),
                    )
            for i in range(n):
                if ai_titles[i]:
                    titles[i] = ai_titles[i]
        except Exception as e:
            st.warning(f"AI title generation failed; using simple titles instead. ({e})")

    chapters: List[Dict[str, Any]] = []
    for c, title in zip(chunks, titles):
        chapters.append(
            {
                "timestamp": _format_timestamp(c["start"]),
                "start_seconds": int(c["start"]),
                "end_seconds": int(c["end"]),
                "title": title,
                "text": c["text"],
            }
        )

    st.subheader("Chapters")
    st.dataframe(
        [{"timestamp": ch["timestamp"], "title": ch["title"]} for ch in chapters],
        use_container_width=True,
        hide_index=True,
    )

    md = _chapters_to_markdown(chapters)
    st.subheader("Copy/paste (Markdown/plain text)")
    st.code(md, language="")

    with st.expander("Show transcript chunks"):
        for ch in chapters:
            st.markdown(f"**{ch['timestamp']} — {ch['title']}**")
            st.write(ch["text"])

    with st.expander("Debug"):
        st.write({"video_id": video_id, "num_lines": len(lines), "num_chunks": len(chunks)})


if __name__ == "__main__":
    main()
