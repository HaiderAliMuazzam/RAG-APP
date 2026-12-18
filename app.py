import streamlit as st
import os
import hashlib
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    PyMuPDFLoader,
    PDFPlumberLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA


load_dotenv()

llm = chat = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2,
    max_output_tokens=1024,
    api_key=os.getenv("Google_API_KEY"),
)
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001", api_key=os.getenv("Google_API_KEY")
)
# Step 2: Streamlit App (UI)

st.set_page_config(page_title="RAG With LangChain", page_icon="📚", layout="wide")
st.title("📚 Retrieval-Augmented Generation")
st.write("Upload and search your documents with an LLM.")

uploaded_file = st.file_uploader("Upload a document", type=["pdf", "txt", "docx"])

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    document_hash = hashlib.sha256(file_bytes).hexdigest()
    with st.spinner("Processing the document..."):
        file_path = f"temp_{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(file_bytes)

        # Load the uploaded document according to its file extension.
        file_name = uploaded_file.name.lower()
        if file_name.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif file_name.endswith(".txt"):
            loader = TextLoader(file_path)
        elif file_name.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
        else:
            st.error("Unsupported file type. Please upload a PDF, TXT, or DOCX file.")
            st.stop()

        docs = loader.load()
        st.success(f"Loaded {len(docs)} document section(s) from {uploaded_file.name}.")
    # Reuse the index on Streamlit reruns; embedding calls consume API quota.
    if st.session_state.get("document_hash") != document_hash:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        splits = text_splitter.split_documents(docs)
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
        st.session_state["document_hash"] = document_hash
        st.session_state["vectorstore"] = vectorstore
    else:
        vectorstore = st.session_state["vectorstore"]
    retriever = vectorstore.as_retriever()

    # Build the retrieval QA chain and let the user ask about the document.
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

    st.success("Document processing complete. You can now ask questions about it.")
    with st.form("question_form"):
        question = st.text_input("Ask a question about your document")
        submitted = st.form_submit_button("Ask")
    if submitted and question.strip():
        with st.spinner("Finding an answer..."):
            try:
                result = qa.invoke({"query": question.strip()})
                st.write(result["result"])
            except Exception as error:
                st.error(f"The answer request failed: {error}")
else:
    st.info("Upload a PDF, TXT, or DOCX file to get started.")

