# AI/ML Internship Assignment – Nexus AI

An AI-powered Flask web application developed as part of the AI/ML Internship Assignment at **UltronIQ IT Solution LLP**.

The project combines Retrieval-Augmented Generation (RAG), machine learning-based message classification, data preprocessing, and document search techniques in one application.

## Project Overview

Nexus AI provides two main functionalities:

1. **RAG-Based Document Assistant:** Answers user questions using information from the provided company documents and identifies the source document.
2. **Message Classification:** Automatically classifies incoming messages into four departments: IT, HR, Finance, and Other.

The project also includes data cleaning, model comparison, and keyword-versus-embedding search evaluation.

## Features

### 1. Data Cleaning
- Identifies missing and repeated messages.
- Removes empty and duplicate records.
- Normalizes text by converting it to lowercase and removing unnecessary whitespace.
- Generates a cleaned CSV dataset.

### 2. RAG Document Assistant
- Loads documents from the `documents` directory.
- Splits document content into smaller text chunks.
- Generates embeddings using Sentence Transformers.
- Retrieves relevant document chunks using semantic similarity.
- Uses the locally running Ollama LLM to generate answers.
- Provides source document references.
- Avoids answering questions unsupported by the available documents.

### 3. Message Classification
Classifies messages into:
- IT
- HR
- Finance
- Other

Machine learning algorithms evaluated:
- Logistic Regression
- Random Forest
- Linear Support Vector Machine (SVM)
- Multinomial Naive Bayes
- XGBoost

The best-performing model is selected using cross-validation and saved for future predictions.

### 4. Keyword Search vs. Embedding Search
- Implements TF-IDF-based keyword retrieval.
- Implements embedding-based semantic retrieval.
- Compares retrieval accuracy and execution time.
- Evaluates both approaches using sample questions.

### 5. Flask Web Interface
The application provides:
- Home dashboard
- AI document assistant
- Message classification interface
- Interactive question and prediction forms

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Flask | Web application framework |
| Pandas | Data cleaning and processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and TF-IDF |
| Sentence Transformers | Text embeddings |
| PyTorch | Embedding model execution |
| Ollama | Local LLM inference |
| Qwen 2.5 7B | Local language model |
| Joblib | Saving and loading ML models |
| HTML, CSS, JavaScript | Frontend development |

## Project Structure

```text
AI_ML_Intern_Assignment/
│
├── app.py
├── check_model.py
├── README.md
├── .gitignore
│
├── data/
│   ├── messages_labelled.csv
│   └── messages_unlabelled.csv
│
├── documents/
│   ├── it_helpdesk_guide.md
│   ├── leave_policy_2024.md
│   ├── leave_policy_2026.md
│   ├── product_faq.md
│   ├── travel_expense_policy.md
│   └── vendor_notice.md
│
├── models/
│   └── best_message_classifier.pkl
│
├── outputs/
│   ├── cleaned_messages.csv
│   ├── model_comparison.csv
│   └── labelled_messages.csv
│
├── src/
│   ├── chunking.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── keyword_retriever.py
│   ├── rag_assistant.py
│   ├── retriever.py
│   └── search_comparison.py
│
├── templates/
│   ├── index.html
│   ├── assistant.html
│   └── classifier.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
└── vector_db/
    ├── embeddings.npy
    └── metadata.json
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Ollama
- Internet connection for installing Python dependencies and downloading the embedding model

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-ML-Intern-Assignment.git
cd AI-ML-Intern-Assignment
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install flask pandas numpy scikit-learn sentence-transformers torch joblib requests xgboost
```

### Step 4: Set Up Ollama

Install Ollama from:

https://ollama.com/

Download the Qwen model:

```bash
ollama pull qwen2.5:7b
```

Ensure Ollama is running locally before using the RAG assistant.

### Step 5: Run the Application

From the project root directory:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## Model and Retrieval Workflow

### RAG Pipeline

```text
Company Documents
       |
       v
Document Loading
       |
       v
Text Chunking
       |
       v
Embedding Generation
       |
       v
Vector Storage
       |
       v
User Question
       |
       v
Semantic Retrieval
       |
       v
Relevant Context
       |
       v
Ollama – Qwen 2.5 7B
       |
       v
Answer with Source References
```

### Message Classification Pipeline

```text
Labelled Messages
       |
       v
Data Cleaning
       |
       v
Text Preprocessing
       |
       v
TF-IDF Vectorization
       |
       v
Model Comparison
       |
       v
Cross-Validation
       |
       v
Best Model Selection
       |
       v
Saved Classification Model
       |
       v
Unlabelled Message Prediction
```

## Evaluation and Results

### Message Classification

The evaluated algorithms were compared using four-fold stratified cross-validation.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Linear SVM | 65.00% | 0.4610 |
| Logistic Regression | 58.33% | 0.4262 |
| Multinomial Naive Bayes | 53.33% | 0.2448 |
| Random Forest | 48.33% | 0.1839 |
| XGBoost | 43.33% | 0.1559 |

**Best model:** Linear SVM based on Macro F1 score.

### Keyword vs. Embedding Search

| Metric | Keyword Search | Embedding Search |
|---|---:|---:|
| Top-3 Hit Rate | 100% | 100% |
| Average Search Time | 0.0016 sec | 0.0160 sec |

Both approaches achieved a 100% Top-3 hit rate on the five-question evaluation set. Keyword search was faster in this experiment, while embedding search supports semantic retrieval.

*Note: These are preliminary results from small evaluation datasets and should not be interpreted as guaranteed performance on larger datasets.*

## Limitations

- The classification dataset is relatively small, so model generalization requires further evaluation.
- Some unlabelled messages are ambiguous and may require human review.
- RAG response quality depends on document quality and retrieval relevance.
- The language model requires Ollama to be installed and running locally.
- Search evaluation uses a limited number of sample questions.

## Future Improvements

- Expand the labelled message dataset.
- Improve classification using additional training examples.
- Add more document formats such as PDF and DOCX.
- Improve RAG retrieval using hybrid search and reranking.
- Add authentication and user management.
- Deploy the application to a cloud platform.

## Author

**Satyam Mali**

Electronics and Telecommunication Engineering

GitHub: https://github.com/mali-109

LinkedIn: https://www.linkedin.com/in/satyam-mali-b58798261/

## Acknowledgement

Developed as part of the AI/ML Internship Assignment for **UltronIQ IT Solution LLP**.
