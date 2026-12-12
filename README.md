# TextPrep AI 📝

TextPrep AI is an AI-powered application for summarizing user-provided text and online news articles. It uses the **BART Transformer model (`facebook/bart-large-cnn`)** to generate abstractive summaries.

## Features

- Summarize user-provided text.
- Summarize online news articles using their URLs.
- Transformer-based abstractive summarization with BART.
- Sentence-based chunking for long documents.
- Multi-stage summarization for documents that exceed the model's input limit.
- Dynamic summary generation length based on input size.
- Displays original word count, summary word count and length reduction.

## Technologies Used

- Python
- Streamlit
- Newspaper4k
- NLTK
- Hugging Face Transformers
- BART (`facebook/bart-large-cnn`)
- PyTorch

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Mtiwari27/TextPrep-AI.git
cd TextPrep-AI
```

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The BART model is downloaded from Hugging Face the first time the application loads. The first launch can therefore take longer and requires an internet connection.

## How It Works

```text
                 Text Input / Article URL
                           |
                           v
                  Article Extraction
                    (Newspaper4k)
                           |
                           v
                 Text Preprocessing
                    (NLTK)
                           |
                           v
                 Sentence-based Chunking
                           |
                           v
                  BART Transformer
                (facebook/bart-large-cnn)
                           |
                           v
               Abstractive Summary Output
                           |
                           v
             Word Count and Length Reduction
```

For long documents, TextPrep AI divides the input into smaller chunks, summarizes each chunk, and combines the results. If the combined text is still too long for BART, it performs additional reduction passes.

## Article Extraction Note

Newspaper4k extracts article content from supported webpages. Some websites may block automated requests, require JavaScript rendering, or return incomplete content. In such cases, use the Text Summarizer tab to paste the article text manually.

## Project Team

**Group 9**

- Nikhil Thakur
- Mukund Tiwari
- Rutik Jaybhaye

## License

This project was developed for academic and educational purposes.
