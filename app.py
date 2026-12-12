import re
from urllib.parse import urlparse

import nltk
import numpy as np
import streamlit as st
import torch
from newspaper import Article, Config
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "facebook/bart-large-cnn"
MAX_INPUT_TOKENS = 900
CHUNK_TARGET_TOKENS = 720
CHUNK_OVERLAP_SENTENCES = 1
MAX_SUMMARY_TOKENS = 150

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

SUMMARY_STYLES = {
    "Concise": {"ratio": 0.16, "minimum": 18, "maximum": 90},
    "Balanced": {"ratio": 0.23, "minimum": 25, "maximum": 125},
    "Detailed": {"ratio": 0.31, "minimum": 35, "maximum": 150},
}


# ============================================================
# STREAMLIT SETUP
# ============================================================

st.set_page_config(
    page_title="TextPrep AI",
    page_icon="📝",
    layout="wide"
)


# ============================================================
# NLP RESOURCES
# ============================================================

@st.cache_resource
def prepare_nltk():
    """Download sentence-tokenizer resources once per app session."""
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass


prepare_nltk()


def clean_article_text(text):
    """
    Normalize whitespace and remove common webpage noise.
    This deliberately avoids aggressive stemming/stop-word removal:
    the generative model needs the original wording and context.
    """
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = []

    boilerplate_patterns = [
        r"^\s*advertisement\s*$",
        r"^\s*read more\s*$",
        r"^\s*subscribe now\s*$",
        r"^\s*sign up for our newsletter\s*$",
        r"^\s*share this article\s*$",
    ]

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(re.match(pattern, stripped, flags=re.I) for pattern in boilerplate_patterns):
            continue
        lines.append(stripped)

    return "\n".join(lines).strip()


def get_sentences(text):
    """Split text into readable sentences with a safe fallback."""
    try:
        sentences = sent_tokenize(text)
    except LookupError:
        sentences = re.split(r"(?<=[.!?])\s+", text)

    return [s.strip() for s in sentences if s.strip()]


# ============================================================
# NLP: TEXTRANK-STYLE SENTENCE IMPORTANCE
# ============================================================

def rank_important_sentences(text, top_n=8):
    """
    Rank sentences using TF-IDF + cosine similarity + TextRank-style
    graph centrality (power iteration).

    This is an NLP signal for identifying globally important content.
    It is NOT used as the final summary; BART still generates the
    abstractive summary from contextual text.
    """
    sentences = get_sentences(text)

    if len(sentences) <= 2:
        return sentences

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=12000
        )
        sentence_vectors = vectorizer.fit_transform(sentences)
        similarity = cosine_similarity(sentence_vectors)

        # Remove self-links and weak links to reduce noise.
        np.fill_diagonal(similarity, 0.0)
        similarity[similarity < 0.05] = 0.0

        row_sums = similarity.sum(axis=1, keepdims=True)
        transition = np.divide(
            similarity,
            row_sums,
            out=np.zeros_like(similarity),
            where=row_sums != 0
        )

        scores = np.ones(len(sentences), dtype=float) / len(sentences)
        damping = 0.85

        for _ in range(40):
            updated = (
                (1.0 - damping) / len(sentences)
                + damping * transition.T.dot(scores)
            )
            if np.abs(updated - scores).sum() < 1e-7:
                scores = updated
                break
            scores = updated

        ranked_indices = np.argsort(scores)[::-1][:top_n]
        # Restore original article order after ranking.
        return [sentences[i] for i in sorted(ranked_indices)]

    except ValueError:
        # Handles text with no useful vocabulary, e.g. only punctuation.
        return sentences[:top_n]


# ============================================================
# LOAD SUMMARIZATION MODEL
# ============================================================

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


# ============================================================
# TOKEN AND CHUNK UTILITIES
# ============================================================

def count_tokens(text, tokenizer):
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_long_sentence(sentence, tokenizer, max_tokens):
    token_ids = tokenizer.encode(sentence, add_special_tokens=False)
    pieces = []

    for start in range(0, len(token_ids), max_tokens):
        piece = tokenizer.decode(
            token_ids[start:start + max_tokens],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        ).strip()
        if piece:
            pieces.append(piece)

    return pieces


def split_into_overlapping_chunks(text, tokenizer, max_tokens=CHUNK_TARGET_TOKENS):
    """
    Sentence-aware chunking with one-sentence overlap.
    Overlap helps preserve context when an idea crosses a chunk boundary.
    """
    sentences = get_sentences(text)
    if not sentences:
        return []

    chunks = []
    current = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence, tokenizer)

        if sentence_tokens > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_tokens = 0
            chunks.extend(split_long_sentence(sentence, tokenizer, max_tokens))
            continue

        separator = 1 if current else 0

        if current and current_tokens + separator + sentence_tokens > max_tokens:
            chunks.append(" ".join(current))

            overlap = current[-CHUNK_OVERLAP_SENTENCES:] if CHUNK_OVERLAP_SENTENCES else []
            current = overlap + [sentence]
            current_tokens = sum(count_tokens(s, tokenizer) for s in current)
            current_tokens += max(0, len(current) - 1)
        else:
            current.append(sentence)
            current_tokens += separator + sentence_tokens

    if current:
        final_chunk = " ".join(current)
        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    return chunks


# ============================================================
# GENERATION
# ============================================================

def generate_bart_summary(
    text,
    tokenizer,
    model,
    device,
    style="Balanced",
    is_intermediate=False
):
    """Generate a summary with a controlled compression target."""
    text = text.strip()
    if not text:
        return ""

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    input_tokens = int(attention_mask.sum().item())

    if is_intermediate:
        ratio, minimum, maximum = 0.24, 16, 105
    else:
        settings = SUMMARY_STYLES[style]
        ratio = settings["ratio"]
        minimum = settings["minimum"]
        maximum = settings["maximum"]

    max_new_tokens = min(
        maximum,
        MAX_SUMMARY_TOKENS,
        max(20, int(input_tokens * ratio))
    )
    min_new_tokens = min(minimum, max_new_tokens)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
            num_beams=5,
            length_penalty=1.15,
            no_repeat_ngram_size=3,
            repetition_penalty=1.12,
            early_stopping=True
        )

    return tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    ).strip()


# ============================================================
# SUMMARY CLEAN-UP
# ============================================================

def normalize_sentence(sentence):
    return re.sub(r"\W+", " ", sentence.lower()).strip()


def clean_generated_summary(summary, article_title=None):
    """Remove repeated sentences and a title echoed as a heading."""
    sentences = get_sentences(summary)
    cleaned = []
    seen = set()

    title_key = normalize_sentence(article_title) if article_title else ""

    for sentence in sentences:
        key = normalize_sentence(sentence)
        if not key or key in seen:
            continue

        # Remove an exact title-only line/sentence if the model echoed it.
        if title_key and key == title_key:
            continue

        seen.add(key)
        cleaned.append(sentence)

    result = " ".join(cleaned).strip()

    # Remove a title prefix if it is repeated verbatim before the summary.
    if title_key and result:
        first = result.split(".")[0]
        if normalize_sentence(first) == title_key:
            result = result[len(first):].lstrip(" .:-")

    return result


# ============================================================
# HIERARCHICAL SUMMARIZATION
# ============================================================

def summarize_long_document(text, tokenizer, model, device, style):
    """
    Map-reduce summarization:
      1. Map: summarize overlapping article chunks.
      2. Reduce: combine and compress chunk summaries if needed.
      3. Final synthesis: ALWAYS run one final BART pass when the
         source had multiple chunks, so the output is one coherent
         document-level summary rather than joined mini-summaries.
    """
    chunks = split_into_overlapping_chunks(text, tokenizer)

    if not chunks:
        return ""

    if len(chunks) == 1:
        return generate_bart_summary(
            chunks[0], tokenizer, model, device, style=style
        )

    progress = st.progress(0, text="Analysing article sections...")
    mapped = []

    try:
        for index, chunk in enumerate(chunks):
            summary = generate_bart_summary(
                chunk,
                tokenizer,
                model,
                device,
                is_intermediate=True
            )
            if summary:
                mapped.append(summary)

            progress.progress(
                (index + 1) / (len(chunks) + 1),
                text=f"Understanding article sections ({index + 1}/{len(chunks)})"
            )

        if not mapped:
            return ""

        # Compress intermediate notes until they fit into one BART input.
        current = mapped
        while count_tokens("\n".join(current), tokenizer) > 760:
            combined = "\n".join(current)
            reduce_chunks = split_into_overlapping_chunks(
                combined, tokenizer, max_tokens=CHUNK_TARGET_TOKENS
            )
            if len(reduce_chunks) >= len(current):
                # A defensive fallback to avoid an infinite reduction loop.
                reduce_chunks = [
                    " ".join(current[i:i + 3])
                    for i in range(0, len(current), 3)
                ]

            reduced = [
                generate_bart_summary(
                    part, tokenizer, model, device, is_intermediate=True
                )
                for part in reduce_chunks
            ]
            reduced = [item for item in reduced if item]
            if not reduced or len(reduced) >= len(current):
                current = reduced or current
                break
            current = reduced

        # Add article-wide salient sentences as supporting context.
        # Limit them so the final synthesis remains within BART's window.
        key_sentences = rank_important_sentences(text, top_n=5)
        key_context = " ".join(key_sentences)
        summary_context = " ".join(current)

        final_context = (
            "Article-wide key details: "
            + key_context
            + "\nSection summaries: "
            + summary_context
        )

        # If key details make the final context too long, retain the map
        # summaries and only the first few globally ranked sentences.
        while count_tokens(final_context, tokenizer) > 850 and key_sentences:
            key_sentences = key_sentences[:-1]
            key_context = " ".join(key_sentences)
            final_context = (
                "Article-wide key details: "
                + key_context
                + "\nSection summaries: "
                + summary_context
            )

        progress.progress(1.0, text="Creating one coherent article summary...")
        final_summary = generate_bart_summary(
            final_context,
            tokenizer,
            model,
            device,
            style=style
        )
        return final_summary

    finally:
        progress.empty()


def summarize_text(text, tokenizer, model, device, style="Balanced", article_title=None):
    cleaned_text = clean_article_text(text)

    if not cleaned_text:
        return "Please enter some text to summarize."

    summary = summarize_long_document(
        cleaned_text,
        tokenizer,
        model,
        device,
        style
    )

    return clean_generated_summary(summary, article_title=article_title)


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

def extract_article(url):
    url = url.strip()
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None, "Enter a valid URL beginning with http:// or https://."

    try:
        config = Config()
        config.browser_user_agent = USER_AGENT
        config.request_timeout = 20

        article = Article(url, config=config)
        article.download()
        article.parse()

        if not article.text.strip():
            return None, (
                "The webpage was reached, but its article text could not "
                "be extracted. Try pasting the article into the Text Summarizer."
            )

        return article, None

    except Exception as error:
        message = str(error)
        lower = message.lower()

        if "403" in message:
            friendly = "The website blocked automated extraction (HTTP 403). "
        elif "429" in message:
            friendly = "The website is rate-limiting requests (HTTP 429). "
        elif "timeout" in lower:
            friendly = "The website took too long to respond. "
        else:
            friendly = "Unable to extract this article. "

        return None, friendly + f"Details: {message}"


# ============================================================
# DISPLAY
# ============================================================

def display_summary(summary, original_text, heading):
    st.subheader(heading)
    st.success(summary)

    original_words = len(original_text.split())
    summary_words = len(summary.split())
    reduction = (
        (1 - summary_words / original_words) * 100
        if original_words else 0
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Original Words", original_words)
    c2.metric("Summary Words", summary_words)
    c3.metric("Length Reduction", f"{reduction:.1f}%")


# ============================================================
# APP UI
# ============================================================

st.title("📝 TextPrep AI")
st.markdown(
    """
    ### AI-Powered Text & News Article Summarizer

    TextPrep AI combines NLP-based content analysis with BART
    abstractive summarization to produce concise, coherent summaries.
    """
)

with st.sidebar:
    st.header("Summary Preferences")
    summary_style = st.selectbox(
        "Summary length",
        ["Concise", "Balanced", "Detailed"],
        index=1,
        help=(
            "Concise gives the main message; Balanced retains key supporting "
            "details; Detailed keeps more of the article's information."
        )
    )
    st.caption(f"Model: {MODEL_NAME}")
    st.caption("NLP: sentence segmentation, TF-IDF, cosine similarity and TextRank-style ranking.")

text_tab, article_tab = st.tabs(["📄 Text Summarizer", "🌐 Article Summarizer"])

with st.spinner("Loading AI summarization model..."):
    tokenizer, model, device = load_model()

with text_tab:
    st.subheader("Summarize Text")
    user_text = st.text_area(
        "Enter the text you want to summarize:",
        height=300,
        placeholder="Paste an article, report, paragraph or other text here..."
    )

    if st.button("✨ Generate Summary", key="text_summary", use_container_width=True):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Analysing context and generating summary..."):
                summary = summarize_text(
                    user_text, tokenizer, model, device, summary_style
                )
            if summary:
                display_summary(summary, user_text, "Generated Summary")
            else:
                st.error("The model could not generate a summary. Try a longer or cleaner input.")

with article_tab:
    st.subheader("Summarize News / Web Article")
    article_url = st.text_input(
        "Enter the article URL:",
        placeholder="https://example.com/news/article"
    )

    if st.button("🌐 Summarize Article", key="article_summary", use_container_width=True):
        if not article_url.strip():
            st.warning("Please enter an article URL.")
        else:
            with st.spinner("Downloading and extracting article..."):
                article, error = extract_article(article_url)

            if error:
                st.error(error)
            else:
                if article.title:
                    st.markdown(f"**Article Title:** {article.title}")
                if article.authors:
                    st.markdown("**Author(s):** " + ", ".join(article.authors))

                article_text = article.text.strip()
                if len(article_text.split()) < 50:
                    st.warning(
                        "Only a small amount of text was extracted. "
                        "The summary may be incomplete."
                    )

                with st.spinner("Analysing article context and generating summary..."):
                    summary = summarize_text(
                        article_text,
                        tokenizer,
                        model,
                        device,
                        summary_style,
                        article_title=article.title
                    )

                if summary:
                    display_summary(summary, article_text, "Generated Article Summary")
                else:
                    st.error("The model could not generate a summary for this article.")

st.markdown("---")
st.markdown(
    """
    **TextPrep AI — Group 9**

    **Members:** Nikhil Thakur, Mukund Tiwari, Rutik Jaybhaye

    Built with Python, Streamlit, Newspaper4k, NLTK, scikit-learn,
    Hugging Face Transformers and PyTorch.
    """
)
