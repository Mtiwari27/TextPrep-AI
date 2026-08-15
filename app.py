import streamlit as st
import nltk
import torch

from newspaper import Article, Config
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "facebook/bart-large-cnn"

# BART input limit is approximately 1024 tokens.
# Keep some margin for special tokens.
MAX_INPUT_TOKENS = 900

# Fixed summary generation settings.
# No user-facing summary length selection.
MIN_SUMMARY_LENGTH = 60
MAX_SUMMARY_LENGTH = 140


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TextPrep AI",
    page_icon="📝",
    layout="wide"
)


# ============================================================
# NLTK RESOURCE
# ============================================================

@st.cache_resource
def download_nltk_resources():
    """Download required NLTK tokenizer data."""

    try:
        nltk.download("punkt_tab", quiet=True)
    except Exception:
        pass


download_nltk_resources()


# ============================================================
# LOAD BART MODEL
# ============================================================

@st.cache_resource
def load_model():
    """
    Load BART tokenizer and model only once.

    Streamlit reruns the application whenever the user
    interacts with it, so cache_resource prevents the
    model from being loaded repeatedly.
    """

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_text_into_chunks(
    text,
    tokenizer,
    max_tokens=MAX_INPUT_TOKENS
):
    """
    Split long documents into sentence-based chunks
    that fit within the BART input limit.
    """

    sentences = sent_tokenize(text)

    if not sentences:
        return []

    chunks = []
    current_chunk = []
    current_token_count = 0

    for sentence in sentences:

        sentence_tokens = tokenizer.encode(
            sentence,
            add_special_tokens=False
        )

        sentence_token_count = len(sentence_tokens)

        # Handle a sentence that is itself too long.
        if sentence_token_count > max_tokens:

            if current_chunk:
                chunks.append(
                    " ".join(current_chunk)
                )

                current_chunk = []
                current_token_count = 0

            truncated_tokens = sentence_tokens[
                :max_tokens
            ]

            truncated_sentence = tokenizer.decode(
                truncated_tokens,
                skip_special_tokens=True
            )

            chunks.append(truncated_sentence)

            continue

        # Start a new chunk if adding the sentence
        # would exceed the token limit.
        if (
            current_token_count +
            sentence_token_count
            > max_tokens
        ):

            if current_chunk:
                chunks.append(
                    " ".join(current_chunk)
                )

            current_chunk = [sentence]
            current_token_count = sentence_token_count

        else:

            current_chunk.append(sentence)

            current_token_count += (
                sentence_token_count
            )

    # Add the final chunk.
    if current_chunk:

        chunks.append(
            " ".join(current_chunk)
        )

    return chunks


# ============================================================
# SUMMARIZE ONE CHUNK
# ============================================================

def summarize_chunk(
    text,
    tokenizer,
    model,
    device
):
    """
    Generate an abstractive summary for one chunk
    using BART.
    """

    if not text.strip():
        return ""

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS
    )

    input_ids = inputs["input_ids"].to(device)

    attention_mask = inputs[
        "attention_mask"
    ].to(device)

    with torch.no_grad():

        summary_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,

            # Fixed summary length
            min_length=MIN_SUMMARY_LENGTH,
            max_length=MAX_SUMMARY_LENGTH,

            # Beam search improves generation quality
            num_beams=4,

            # Avoid repetitive phrases
            no_repeat_ngram_size=3,

            length_penalty=1.0,

            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary.strip()


# ============================================================
# COMPLETE DOCUMENT SUMMARIZATION
# ============================================================

def summarize_text(
    text,
    tokenizer,
    model,
    device
):
    """
    Summarize text using BART.

    Short text:
        Directly summarized by BART.

    Long text:
        Split into chunks.
        Each chunk is summarized.
        Chunk summaries are combined.
        Combined summaries are summarized again if necessary.
    """

    text = text.strip()

    if not text:

        return (
            "Please enter some text to summarize."
        )

    # --------------------------------------------------------
    # Split document into manageable chunks
    # --------------------------------------------------------

    chunks = split_text_into_chunks(
        text,
        tokenizer
    )

    if not chunks:

        return (
            "Unable to process the supplied text."
        )

    # --------------------------------------------------------
    # Single chunk
    # --------------------------------------------------------

    if len(chunks) == 1:

        return summarize_chunk(
            chunks[0],
            tokenizer,
            model,
            device
        )

    # --------------------------------------------------------
    # Multiple chunks
    # --------------------------------------------------------

    chunk_summaries = []

    progress = st.progress(
        0,
        text="Summarizing document..."
    )

    for index, chunk in enumerate(chunks):

        summary = summarize_chunk(
            chunk,
            tokenizer,
            model,
            device
        )

        if summary:
            chunk_summaries.append(summary)

        progress.progress(
            (index + 1) / len(chunks),
            text=(
                f"Summarizing section "
                f"{index + 1} of {len(chunks)}..."
            )
        )

    progress.empty()

    combined_summary = " ".join(
        chunk_summaries
    )

    # --------------------------------------------------------
    # Second summarization stage for long documents
    # --------------------------------------------------------

    combined_tokens = tokenizer.encode(
        combined_summary,
        add_special_tokens=False
    )

    if len(combined_tokens) > MAX_INPUT_TOKENS:

        second_chunks = split_text_into_chunks(
            combined_summary,
            tokenizer
        )

        second_summaries = []

        for chunk in second_chunks:

            summary = summarize_chunk(
                chunk,
                tokenizer,
                model,
                device
            )

            if summary:
                second_summaries.append(summary)

        combined_summary = " ".join(
            second_summaries
        )

    return combined_summary


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

def extract_article(url):
    """
    Download and parse an article using Newspaper3k.

    A browser-like User-Agent is supplied because some
    websites reject requests that look like automated clients.
    """

    try:

        config = Config()

        config.browser_user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 "
            "(KHTML, like Gecko) "
            "Chrome/151.0.0.0 Safari/537.36"
        )

        config.request_timeout = 15

        article = Article(
            url,
            config=config
        )

        article.download()
        article.parse()

        if not article.text.strip():

            return None, (
                "The webpage was reached, but "
                "article text could not be extracted."
            )

        return article, None

    except Exception as e:

        error_message = str(e)

        if "403" in error_message:

            return None, (
                "This website is blocking automated "
                "article extraction (HTTP 403). "
                "Please try another news article URL "
                "or paste the article text into the "
                "Text Summarizer."
            )

        return None, (
            f"Unable to process the article: "
            f"{error_message}"
        )


# ============================================================
# LOAD MODEL
# ============================================================

with st.spinner(
    "Loading AI summarization model..."
):

    tokenizer, model, device = load_model()


# ============================================================
# HEADER
# ============================================================

st.title("📝 TextPrep AI")

st.markdown(
    """
    ### AI-Powered Text & News Article Summarizer

    TextPrep AI uses a **BART Transformer model** to
    generate concise **abstractive summaries** from
    text and online articles.
    """
)


# ============================================================
# SYSTEM INFORMATION
# ============================================================

if torch.cuda.is_available():

    st.success(
        "🚀 GPU detected — AI summarization is running "
        "on GPU."
    )

else:

    st.info(
        "💻 Running on CPU — summarization may take "
        "some time for large documents."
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

    st.subheader(
        "Summarize Text"
    )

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

            st.warning(
                "Please enter some text first."
            )

        else:

            original_words = len(
                user_text.split()
            )

            with st.spinner(
                "Generating AI summary..."
            ):

                summary = summarize_text(
                    user_text,
                    tokenizer,
                    model,
                    device
                )

            summary_words = len(
                summary.split()
            )

            st.subheader(
                "Generated Summary"
            )

            st.success(summary)

            # Summary statistics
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
                        1 -
                        summary_words /
                        original_words
                    ) * 100

                    st.metric(
                        "Compression",
                        f"{reduction:.1f}%"
                    )


# ============================================================
# ARTICLE SUMMARIZER
# ============================================================

with article_tab:

    st.subheader(
        "Summarize News / Web Article"
    )

    article_url = st.text_input(
        "Enter the article URL:",
        placeholder=(
            "https://example.com/news/article"
        )
    )

    if st.button(
        "🌐 Summarize Article",
        key="article_summary",
        use_container_width=True
    ):

        if not article_url.strip():

            st.warning(
                "Please enter an article URL."
            )

        else:

            with st.spinner(
                "Downloading and extracting article..."
            ):

                article, error = extract_article(
                    article_url
                )

            if error:

                st.error(error)

            else:

                # --------------------------------------------
                # Article information
                # --------------------------------------------

                if article.title:

                    st.markdown(
                        f"**Article Title:** "
                        f"{article.title}"
                    )

                if article.authors:

                    st.markdown(
                        "**Author(s):** "
                        + ", ".join(
                            article.authors
                        )
                    )

                article_text = article.text

                original_words = len(
                    article_text.split()
                )

                # --------------------------------------------
                # Summarization
                # --------------------------------------------

                with st.spinner(
                    "Generating AI summary..."
                ):

                    summary = summarize_text(
                        article_text,
                        tokenizer,
                        model,
                        device
                    )

                summary_words = len(
                    summary.split()
                )

                st.subheader(
                    "Generated Article Summary"
                )

                st.success(summary)

                # --------------------------------------------
                # Statistics
                # --------------------------------------------

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Article Words",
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
                            1 -
                            summary_words /
                            original_words
                        ) * 100

                        st.metric(
                            "Compression",
                            f"{reduction:.1f}%"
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

    Built using **Python, Streamlit, NLP and
    Transformer-based abstractive summarization.**
    """
)
