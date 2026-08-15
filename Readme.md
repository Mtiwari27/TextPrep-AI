# TextPrep AI 📝

TextPrep AI is an AI-powered application for summarizing text and online news articles. It uses the **BART Transformer model** to generate concise abstractive summaries.

## Features

* Summarize user-provided text
* Summarize online news/web articles using their URL
* Transformer-based abstractive summarization
* Supports long articles using text chunking
* Displays summary statistics such as word count and compression

## Technologies Used

* Python
* Streamlit
* Hugging Face Transformers
* BART (`facebook/bart-large-cnn`)
* PyTorch
* NLTK
* Newspaper3k

## Installation

Clone the repository:

```bash
git clone https://github.com/Mtiwari27/TextPrep-AI.git
cd TextPrep-AI
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## How It Works

```text
Text / Article URL
        ↓
Article Extraction
        ↓
Text Processing
        ↓
BART Transformer
        ↓
Abstractive Summary
```

For long articles, the text is divided into smaller chunks before being processed by the BART model.

## Team

**Group 9**

* Nikhil Thakur
* Mukund Tiwari
* Rutik Jaybhaye

## License

This project was developed for academic/educational purposes.
