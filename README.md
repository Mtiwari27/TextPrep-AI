# TextPrep AI – Text & Article Summarization

TextPrep AI is a Python-based NLP application that generates **extractive summaries** from user-provided text and online news articles. It identifies important sentences from the input and combines them to produce a shorter version while preserving key information.

The application provides a simple interface through Streamlit, allowing users to enter text directly or provide an article URL for summarization.

## Features

- **Text Summarization:** Generate extractive summaries from user-provided text.
- **Article Summarization:** Extract and summarize content directly from online news article URLs.
- **Article Extraction:** Retrieve article content using Newspaper4k.
- **Sentence Ranking:** Identify important sentences using NLP techniques.
- **Interactive Interface:** Use the application through a Streamlit-based web interface.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Newspaper4k | Extracting text from online articles |
| NLTK | Text processing and sentence tokenization |
| TF-IDF | Converting sentences into numerical feature vectors |
| Cosine Similarity | Measuring similarity between sentences |
| TextRank | Ranking sentences based on their importance |
| Scikit-learn | TF-IDF vectorization and similarity calculations |


## Project Pipeline

The following flowchart illustrates the workflow of TextPrep AI:

```mermaid
flowchart TD
    A([User Input]) --> B{Input Type}

    B -->|Text| C[User-Provided Text]
    B -->|URL| D[Newspaper4k]
    
    D --> E[Extract Article Content]
    C --> F[Input Text]
    E --> F

    F --> G[Text Preprocessing]
    G --> H[Sentence Tokenization]
    H --> I[TF-IDF Vectorization]
    I --> J[Cosine Similarity]
    J --> K[TextRank-Based Sentence Ranking]
    K --> L[Select Important Sentences]
    L --> M[Generate Extractive Summary]
    M --> N[Display Summary]
    N --> O([Streamlit Application])

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef process fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d

    class A,B,C,D,E,F input
    class G,H,I,J,K,L process
    class M,N,O output
```


### How It Works

1. **Input:** The user provides text directly or enters the URL of an online news article.
2. **Article Extraction:** For URL-based input, Newspaper4k extracts the article content.
3. **Text Preprocessing:** The extracted or entered text is processed and divided into individual sentences using NLTK.
4. **TF-IDF Vectorization:** Sentences are converted into numerical vectors based on the importance of their words.
5. **Sentence Similarity:** Cosine Similarity is used to measure relationships between sentence vectors.
6. **Sentence Ranking:** Important sentences are ranked using the TextRank-based approach.
7. **Summary Generation:** The top-ranked sentences are selected to form an extractive summary.
8. **Output:** The generated summary is displayed through the Streamlit interface.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Mtiwari27/TextPrep-AI.git
```

### 2. Navigate to the Project Directory

```bash
cd TextPrep-AI
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Extractive Summarization

TextPrep AI uses an extractive summarization approach. Instead of generating entirely new sentences, it identifies and selects important sentences from the original input.

This approach helps retain the original wording and key information while reducing the overall length of the text.

## Project Team

- Nikhil Thakur
- Mukund Tiwari
- Rutik Jaybhaye

## License

This project is available for educational and learning purposes. Add a license file to the repository if you intend to distribute it under a specific open-source license.
