import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load API key from .env
load_dotenv()

st.set_page_config(page_title="PDF RAG Q&A", page_icon="📄")
st.title("📄 PDF Question-Answering (RAG) App")
st.write("Upload any PDF and ask questions about its topic or key highlights.")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 1. PDF Upload
uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file is not None:
    if "vector_store" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
        with st.spinner("Reading PDF and creating vector database..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            # 2. Read & Parse PDF
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()

            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)

            # 3. Convert to Embeddings & Store in Vector DB (FAISS)
            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
            vector_store = FAISS.from_documents(splits, embeddings)
            vector_store.save_local("faiss_index")

            st.session_state.vector_store = vector_store
            st.session_state.file_name = uploaded_file.name
            os.remove(tmp_path)
            
        st.success(f"'{uploaded_file.name}' processed and stored in FAISS Vector DB!")

    # 4. Input Question
    st.subheader("Ask a Question")
    st.caption("Examples: 'What is the main topic discussed in the pdf?' or 'What are the key highlights discussed in the pdf?'")
    
    user_question = st.text_input("Enter your question:")

    if user_question:
        with st.spinner("Searching document and generating answer..."):
            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
            
            prompt = ChatPromptTemplate.from_template("""
            Answer the following question based only on the provided PDF context. 
            If the answer is not in the context, say you cannot find it in the document.
            
            Context:
            {context}
            
            Question: {question}
            """)

            retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 5})

            # Modern LangChain RAG Chain (LCEL)
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )

            # 5. Get Response
            answer = rag_chain.invoke(user_question)
            
            st.markdown("### Answer:")
            st.write(answer)
