import streamlit as st
import nltk
import torch

from newspaper import Article, Config
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from urllib.parse import urlparse


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "facebook/bart-large-cnn"

# Keep a safety margin below BART's encoder input limit.
MAX_INPUT_TOKENS = 900

# Generation limits are calculated dynamically for each input.
MAX_SUMMARY_TOKENS = 140
MAX_REDUCTION_PASSES = 5

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TextPrep AI",
    page_icon="📝",
    layout="wide"
)


# ============================================================
# NLTK RESOURCES
# ============================================================

@st.cache_resource
def download_nltk_resources():
    """Download sentence-tokenizer resources once."""

    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass


download_nltk_resources()


# ============================================================
# LOAD BART MODEL
# ============================================================

@st.cache_resource
def load_model():
    """Load and cache the tokenizer and BART model."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ============================================================
# TOKEN UTILITIES
# ============================================================

def count_tokens(text, tokenizer):
    """Count tokens without adding special tokens."""

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )


def split_oversized_sentence(sentence, tokenizer, max_tokens):
    """Split a single sentence that exceeds the chunk token limit."""

    token_ids = tokenizer.encode(
        sentence,
        add_special_tokens=False
    )

    pieces = []

    for start in range(0, len(token_ids), max_tokens):
        piece_ids = token_ids[start:start + max_tokens]

        piece = tokenizer.decode(
            piece_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        ).strip()

        if piece:
            pieces.append(piece)

    return pieces


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_text_into_chunks(
    text,
    tokenizer,
    max_tokens=MAX_INPUT_TOKENS
):
    """
    Split text into sentence-based chunks.

    Long individual sentences are split at token boundaries so
    that no chunk exceeds the configured token budget.
    """

    text = text.strip()

    if not text:
        return []

    try:
        sentences = sent_tokenize(text)
    except LookupError:
        # Fallback for an unavailable NLTK tokenizer resource.
        sentences = [text]

    if not sentences:
        sentences = [text]

    chunks = []
    current_sentences = []
    current_token_count = 0

    def flush_current_chunk():
        if current_sentences:
            chunks.append(" ".join(current_sentences))

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_token_count = count_tokens(
            sentence,
            tokenizer
        )

        # Handle a sentence that is larger than the chunk limit.
        if sentence_token_count > max_tokens:
            flush_current_chunk()
            current_sentences = []
            current_token_count = 0

            chunks.extend(
                split_oversized_sentence(
                    sentence,
                    tokenizer,
                    max_tokens
                )
            )
            continue

        # Account for a small separator allowance between sentences.
        separator_tokens = 1 if current_sentences else 0

        if (
            current_token_count
            + separator_tokens
            + sentence_token_count
            > max_tokens
        ):
            flush_current_chunk()
            current_sentences = [sentence]
            current_token_count = sentence_token_count
        else:
            current_sentences.append(sentence)
            current_token_count += (
                separator_tokens + sentence_token_count
            )

    flush_current_chunk()

    return [
        chunk.strip()
        for chunk in chunks
        if chunk.strip()
    ]


# ============================================================
# SUMMARIZE ONE CHUNK
# ============================================================

def summarize_chunk(text, tokenizer, model, device):
    """Generate an abstractive summary for one text chunk."""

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

    input_token_count = int(attention_mask.sum().item())

    # Scale the output budget to the input size. This avoids
    # forcing every short input to produce a 60-token summary.
    max_new_tokens = min(
        MAX_SUMMARY_TOKENS,
        max(12, int(input_token_count * 0.40))
    )

    min_new_tokens = min(
        35,
        max(5, int(max_new_tokens * 0.45))
    )

    # Never request a minimum larger than the maximum.
    min_new_tokens = min(min_new_tokens, max_new_tokens)

    with torch.inference_mode():
        summary_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )

    return summary.strip()


# ============================================================
# SUMMARIZE A COLLECTION OF CHUNKS
# ============================================================

def summarize_chunks_with_progress(
    chunks,
    tokenizer,
    model,
    device,
    progress_label
):
    """Summarize multiple chunks and show progress in Streamlit."""

    summaries = []

    progress = st.progress(
        0,
        text=progress_label
    )

    try:
        for index, chunk in enumerate(chunks):
            summary = summarize_chunk(
                chunk,
                tokenizer,
                model,
                device
            )

            if summary:
                summaries.append(summary)

            progress.progress(
                (index + 1) / len(chunks),
                text=(
                    f"{progress_label} "
                    f"({index + 1}/{len(chunks)})"
                )
            )
    finally:
        progress.empty()

    return summaries


# ============================================================
# COMPLETE DOCUMENT SUMMARIZATION
# ============================================================

def summarize_text(text, tokenizer, model, device):
    """
    Summarize a document using hierarchical summarization.

    1. Split the document into BART-sized chunks.
    2. Summarize each chunk.
    3. If the combined summaries are still too long, split and
       summarize them again.
    4. Stop when the result fits the input budget, stops
       shrinking, or reaches the maximum number of passes.
    """

    text = " ".join(text.split())

    if not text:
        return "Please enter some text to summarize."

    chunks = split_text_into_chunks(
        text,
        tokenizer
    )

    if not chunks:
        return "Unable to process the supplied text."

    # A single chunk can be summarized directly.
    if len(chunks) == 1:
        return summarize_chunk(
            chunks[0],
            tokenizer,
            model,
            device
        )

    current_chunks = chunks
    combined_summary = ""

    for pass_number in range(MAX_REDUCTION_PASSES):
        if len(current_chunks) == 1:
            combined_summary = summarize_chunk(
                current_chunks[0],
                tokenizer,
                model,
                device
            )
            break

        summaries = summarize_chunks_with_progress(
            current_chunks,
            tokenizer,
            model,
            device,
            progress_label=(
                "Summarizing document"
                if pass_number == 0
                else "Refining long-document summary"
            )
        )

        if not summaries:
            return "Unable to generate a summary for this text."

        combined_summary = " ".join(summaries).strip()

        combined_token_count = count_tokens(
            combined_summary,
            tokenizer
        )

        # The combined result is now small enough for BART.
        if combined_token_count <= MAX_INPUT_TOKENS:
            break

        # Prepare another reduction pass.
        next_chunks = split_text_into_chunks(
            combined_summary,
            tokenizer
        )

        if not next_chunks:
            break

        # Avoid endless processing if another pass does not
        # reduce the amount of text.
        previous_token_count = count_tokens(
            " ".join(current_chunks),
            tokenizer
        )

        next_token_count = count_tokens(
            " ".join(next_chunks),
            tokenizer
        )

        if next_token_count >= previous_token_count:
            break

        current_chunks = next_chunks

    return combined_summary or "Unable to generate a summary."


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

def extract_article(url):
    """
    Download and parse an online article using Newspaper4k.

    Newspaper4k retains the familiar newspaper import/API.
    Some websites may still block automated extraction.
    """

    url = url.strip()

    parsed_url = urlparse(url)

    if (
        parsed_url.scheme not in ("http", "https")
        or not parsed_url.netloc
    ):
        return None, (
            "Please enter a valid article URL beginning "
            "with http:// or https://."
        )

    try:
        config = Config()
        config.browser_user_agent = USER_AGENT
        config.request_timeout = 20

        article = Article(
            url,
            config=config
        )

        article.download()
        article.parse()

        if not article.text.strip():
            return None, (
                "The webpage was reached, but article text "
                "could not be extracted. Try another URL or "
                "paste the article text into the Text Summarizer."
            )

        return article, None

    except Exception as error:
        error_message = str(error)
        error_lower = error_message.lower()

        if "403" in error_message:
            message = (
                "This website returned HTTP 403 and may be "
                "blocking automated article extraction. "
            )
        elif "429" in error_message:
            message = (
                "This website is rate-limiting requests. "
            )
        elif "timeout" in error_lower:
            message = (
                "The website took too long to respond. "
            )
        else:
            message = "Unable to process the article. "

        return None, (
            message
            + "Try another news article URL or paste the "
            "article text into the Text Summarizer. "
            + f"Details: {error_message}"
        )


# ============================================================
# DISPLAY SUMMARY AND STATISTICS
# ============================================================

def display_summary_and_statistics(
    summary,
    original_text,
    summary_heading
):
    """Display the generated summary and its basic statistics."""

    original_words = len(original_text.split())
    summary_words = len(summary.split())

    st.subheader(summary_heading)
    st.success(summary)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Original Words",
            original_words
        )

    with col2:
        st.metric(
            "Summary Words",
            summary_words
        )

    with col3:
        if original_words > 0:
            reduction = (
                1 - summary_words / original_words
            ) * 100

            st.metric(
                "Length Reduction",
                f"{reduction:.1f}%"
            )


# ============================================================
# LOAD MODEL
# ============================================================

with st.spinner("Loading AI summarization model..."):
    tokenizer, model, device = load_model()


# ============================================================
# HEADER
# ============================================================

st.title("📝 TextPrep AI")

st.markdown(
    """
    ### AI-Powered Text & News Article Summarizer

    TextPrep AI uses the **BART Transformer model** to generate
    concise **abstractive summaries** from text and online articles.
    """
)


# ============================================================
# INPUT TABS
# ============================================================

text_tab, article_tab = st.tabs(
    [
        "📄 Text Summarizer",
        "🌐 Article Summarizer"
    ]
)


# ============================================================
# TEXT SUMMARIZER
# ============================================================

with text_tab:
    st.subheader("Summarize Text")

    user_text = st.text_area(
        "Enter the text you want to summarize:",
        height=300,
        placeholder=(
            "Paste an article, report, paragraph, "
            "or any other text here..."
        )
    )

    if st.button(
        "✨ Generate Summary",
        key="text_summary",
        use_container_width=True
    ):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Generating AI summary..."):
                summary = summarize_text(
                    user_text,
                    tokenizer,
                    model,
                    device
                )

            display_summary_and_statistics(
                summary,
                user_text,
                "Generated Summary"
            )


# ============================================================
# ARTICLE SUMMARIZER
# ============================================================

with article_tab:
    st.subheader("Summarize News / Web Article")

    article_url = st.text_input(
        "Enter the article URL:",
        placeholder="https://example.com/news/article"
    )

    if st.button(
        "🌐 Summarize Article",
        key="article_summary",
        use_container_width=True
    ):
        if not article_url.strip():
            st.warning("Please enter an article URL.")
        else:
            with st.spinner(
                "Downloading and extracting article..."
            ):
                article, error = extract_article(article_url)

            if error:
                st.error(error)
            else:
                if article.title:
                    st.markdown(
                        f"**Article Title:** {article.title}"
                    )

                if article.authors:
                    st.markdown(
                        "**Author(s):** "
                        + ", ".join(article.authors)
                    )

                article_text = article.text.strip()
                article_word_count = len(article_text.split())

                if article_word_count < 50:
                    st.warning(
                        "Only a small amount of text was extracted. "
                        "The summary may be incomplete; consider "
                        "pasting the full article text in the "
                        "Text Summarizer."
                    )

                with st.spinner("Generating AI summary..."):
                    summary = summarize_text(
                        article_text,
                        tokenizer,
                        model,
                        device
                    )

                display_summary_and_statistics(
                    summary,
                    article_text,
                    "Generated Article Summary"
                )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    ### TextPrep AI

    **Group-9**

    **Members:** Nikhil Thakur, Mukund Tiwari, Rutik Jaybhaye

    Built using **Python, Streamlit, Newspaper4k, NLTK,
    PyTorch and Transformer-based abstractive summarization.**
    """
)
