# 📄 PDF Question-Answering (RAG) Application

A generic Retrieval-Augmented Generation (RAG) application built using **Python, LangChain, FAISS, Streamlit, and Google Gemini API**. 

## 🚀 Features
- **Generic PDF Input:** Upload any PDF document on any topic.
- **Document Parsing & Chunking:** Extracts text using `PyPDFLoader` and splits it into overlapping chunks via `RecursiveCharacterTextSplitter`.
- **Embeddings & Vector Store:** Generates embeddings using Google's `gemini-embedding-001` model and stores them locally in a **FAISS** vector database.
- **Context-Aware Q&A:** Uses `gemini-3.5-flash-lite` via LangChain LCEL to answer questions (such as main topic and key highlights) strictly from the uploaded PDF.

## 🛠️ Setup & Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com
   cd pdf-rag-app
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the root directory and add your API key:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```
5. Run the app:
   ```bash
   streamlit run app.py
   ```
