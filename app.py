import streamlit as st
import nltk
import torch

from newspaper import Article
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "facebook/bart-large-cnn"

# BART works with approximately 1024 input tokens.
# We leave a little room below the maximum for safety.
MAX_INPUT_TOKENS = 900

# Generation settings
SUMMARY_SETTINGS = {
    "Short": {
        "min_length": 30,
        "max_length": 80
    },
    "Medium": {
        "min_length": 60,
        "max_length": 140
    },
    "Long": {
        "min_length": 100,
        "max_length": 220
    }
}


# ============================================================
# NLTK RESOURCE
# ============================================================

@st.cache_resource
def download_nltk_resources():
    """
    Download the sentence tokenizer required by NLTK.
    """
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
    Load the BART tokenizer and model only once.

    Streamlit reruns the script whenever the user interacts
    with the application, so cache_resource prevents the
    ~1.6 GB model from being loaded repeatedly.
    """

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    # Use GPU if available, otherwise CPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_text_into_chunks(text, tokenizer, max_tokens=MAX_INPUT_TOKENS):
    """
    Split long text into sentence-based chunks that fit
    within BART's input token limit.

    Sentence boundaries are preserved so that chunks do not
    cut sentences in the middle.
    """

    sentences = sent_tokenize(text)

    if not sentences:
        return []

    chunks = []
    current_chunk = []
    current_tokens = 0

    for sentence in sentences:

        sentence_tokens = tokenizer.encode(
            sentence,
            add_special_tokens=False
        )

        sentence_length = len(sentence_tokens)

        # If a single sentence is too long, truncate it.
        if sentence_length > max_tokens:

            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_tokens = 0

            truncated_tokens = sentence_tokens[:max_tokens]

            truncated_sentence = tokenizer.decode(
                truncated_tokens,
                skip_special_tokens=True
            )

            chunks.append(truncated_sentence)
            continue

        # If adding this sentence exceeds the limit,
        # finish the current chunk first.
        if current_tokens + sentence_length > max_tokens:

            if current_chunk:
                chunks.append(" ".join(current_chunk))

            current_chunk = [sentence]
            current_tokens = sentence_length

        else:
            current_chunk.append(sentence)
            current_tokens += sentence_length

    # Add remaining sentences.
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ============================================================
# SUMMARIZE A SINGLE CHUNK
# ============================================================

def summarize_chunk(
    text,
    tokenizer,
    model,
    device,
    min_length=60,
    max_length=140
):
    """
    Generate an abstractive summary for a single text chunk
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
    attention_mask = inputs["attention_mask"].to(device)

    # Prevent min_length from exceeding the maximum.
    min_length = min(min_length, max_length - 5)

    with torch.no_grad():
        summary_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            length_penalty=1.0,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary.strip()


# ============================================================
# FULL DOCUMENT SUMMARIZATION
# ============================================================

def summarize_text(text, summary_length, tokenizer, model, device):
    """
    Summarize text using BART.

    Short documents:
        -> summarized directly.

    Long documents:
        -> split into chunks
        -> summarize each chunk
        -> combine chunk summaries
        -> summarize again if necessary
    """

    text = text.strip()

    if not text:
        return "Please enter some text to summarize."

    settings = SUMMARY_SETTINGS[summary_length]

    # Create chunks based on BART's input capacity.
    chunks = split_text_into_chunks(
        text,
        tokenizer,
        MAX_INPUT_TOKENS
    )

    if not chunks:
        return "Unable to process the supplied text."

    # --------------------------------------------------------
    # Short document
    # --------------------------------------------------------

    if len(chunks) == 1:

        return summarize_chunk(
            chunks[0],
            tokenizer,
            model,
            device,
            settings["min_length"],
            settings["max_length"]
        )

    # --------------------------------------------------------
    # Long document
    # --------------------------------------------------------

    chunk_summaries = []

    progress_bar = st.progress(
        0,
        text="Summarizing document..."
    )

    for i, chunk in enumerate(chunks):

        summary = summarize_chunk(
            chunk,
            tokenizer,
            model,
            device,
            settings["min_length"],
            settings["max_length"]
        )

        if summary:
            chunk_summaries.append(summary)

        progress_bar.progress(
            (i + 1) / len(chunks),
            text=f"Summarizing section {i + 1} of {len(chunks)}..."
        )

    progress_bar.empty()

    combined_summary = " ".join(chunk_summaries)

    # --------------------------------------------------------
    # If combined summaries are still too long,
    # summarize them again.
    # --------------------------------------------------------

    combined_tokens = tokenizer.encode(
        combined_summary,
        add_special_tokens=False
    )

    if len(combined_tokens) > MAX_INPUT_TOKENS:

        second_level_chunks = split_text_into_chunks(
            combined_summary,
            tokenizer,
            MAX_INPUT_TOKENS
        )

        second_level_summaries = []

        for chunk in second_level_chunks:

            summary = summarize_chunk(
                chunk,
                tokenizer,
                model,
                device,
                settings["min_length"],
                settings["max_length"]
            )

            if summary:
                second_level_summaries.append(summary)

        combined_summary = " ".join(
            second_level_summaries
        )

    # --------------------------------------------------------
    # Final compression if still necessary.
    # --------------------------------------------------------

    final_tokens = tokenizer.encode(
        combined_summary,
        add_special_tokens=False
    )

    if len(final_tokens) > MAX_INPUT_TOKENS:

        combined_summary = summarize_chunk(
            combined_summary,
            tokenizer,
            model,
            device,
            settings["min_length"],
            settings["max_length"]
        )

    return combined_summary


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

def extract_article(url):
    """
    Download and parse article content from a URL
    using Newspaper3k.
    """

    try:

        article = Article(url)

        article.download()
        article.parse()

        if not article.text.strip():

            return None, (
                "Could not extract article text from this URL. "
                "Please check the URL or try another article."
            )

        return article, None

    except Exception as e:

        return None, (
            f"Unable to process the article: {str(e)}"
        )


# ============================================================
# STREAMLIT APPLICATION
# ============================================================

st.set_page_config(
    page_title="TextPrep AI",
    page_icon="📝",
    layout="wide"
)


# ============================================================
# HEADER
# ============================================================

st.title("📝 TextPrep AI")

st.markdown(
    """
    ### Intelligent Text & News Article Summarizer

    TextPrep AI uses a **Transformer-based BART model** to
    generate concise abstractive summaries from text and
    online articles.
    """
)


# ============================================================
# LOAD MODEL
# ============================================================

with st.spinner("Loading AI summarization model..."):

    tokenizer, model, device = load_model()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Summarization Settings")

summary_length = st.sidebar.selectbox(
    "Summary Length",
    ["Short", "Medium", "Long"],
    index=1
)

st.sidebar.markdown("---")

if torch.cuda.is_available():

    st.sidebar.success("🚀 GPU detected")

else:

    st.sidebar.info(
        "💻 Running on CPU. "
        "Summarization may take longer."
    )


# ============================================================
# INPUT TABS
# ============================================================

text_tab, article_tab = st.tabs(
    ["📄 Text Summarizer", "🌐 Article Summarizer"]
)


# ============================================================
# TEXT SUMMARIZATION
# ============================================================

with text_tab:

    st.subheader("Summarize Text")

    user_text = st.text_area(
        "Enter the text you want to summarize:",
        height=300,
        placeholder=(
            "Paste an article, paragraph, report, "
            "or any other text here..."
        )
    )

    if st.button(
        "✨ Generate Summary",
        key="text_summary_button",
        use_container_width=True
    ):

        if not user_text.strip():

            st.warning(
                "Please enter some text before generating "
                "a summary."
            )

        else:

            original_words = len(
                user_text.split()
            )

            with st.spinner(
                "Generating abstractive summary..."
            ):

                summary = summarize_text(
                    user_text,
                    summary_length,
                    tokenizer,
                    model,
                    device
                )

            summary_words = len(
                summary.split()
            )

            st.subheader("Generated Summary")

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
                        1 -
                        (summary_words / original_words)
                    ) * 100

                    st.metric(
                        "Compression",
                        f"{reduction:.1f}%"
                    )


# ============================================================
# ARTICLE SUMMARIZATION
# ============================================================

with article_tab:

    st.subheader("Summarize News / Web Article")

    article_url = st.text_input(
        "Enter the article URL:",
        placeholder="https://example.com/news/article"
    )

    if st.button(
        "🌐 Summarize Article",
        key="article_summary_button",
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

                # Article information
                st.markdown(
                    f"**Article Title:** "
                    f"{article.title}"
                )

                if article.authors:

                    st.markdown(
                        "**Author(s):** "
                        + ", ".join(article.authors)
                    )

                article_text = article.text

                original_words = len(
                    article_text.split()
                )

                with st.spinner(
                    "Generating AI summary..."
                ):

                    summary = summarize_text(
                        article_text,
                        summary_length,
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
                            (summary_words /
                             original_words)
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

    Developed using **Python, Streamlit, NLP and
    Transformer-based abstractive summarization.**
    """
)
