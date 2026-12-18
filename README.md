# RAG With LangChain

A Streamlit prototype that accepts PDF, TXT, and DOCX files, indexes their text with FAISS and Google Gemini embeddings, and answers questions using Gemini.

## Setup

Use Python 3.11 or newer. From this folder, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set the Gemini API key in a local `.env` file. Do not commit this file:

```env
Google_API_KEY=your_api_key_here
```

Run the app:

```bash
python -m streamlit run app.py
```

Upload a PDF, TXT, or DOCX file, wait for indexing to finish, enter a question, and select **Ask**.

## Notes

- Gemini API usage is subject to the account's model quota and billing tier.
- The FAISS index is held in the current Streamlit session; restarting the app clears it.
- Uploaded documents and temporary files should not be committed to the repository.
