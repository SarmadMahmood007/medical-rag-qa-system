"""
Streamlit Medical RAG QA Demo - WORKING VERSION
"""

import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

st.set_page_config(
    page_title="Medical RAG QA System",
    page_icon="🏥",
    layout="wide"
)

@st.cache_resource
def load_rag_system():
    """Load and cache the RAG system"""
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name='all-MiniLM-L6-v2',
            model_kwargs={'device': 'cpu'}
        )
        
        # FIXED: Try-except for FAISS loading
        try:
            vectorstore = FAISS.load_local(
                'vector_store',
                embeddings,
                allow_dangerous_deserialization=True
            )
        except TypeError:
            vectorstore = FAISS.load_local(
                'vector_store',
                embeddings
            )
        
        # FIXED: Using gemini-1.5-flash
        llm = ChatGoogleGenerativeAI(
            model="models/gemini-1.5-flashs",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.3,
            convert_system_message_to_human=True
        )
        
        template = """You are a medical assistant. Use the context to answer accurately.

Context: {context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        
        return qa_chain
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def main():
    st.title("🏥 Medical RAG QA System")
    st.write("AI-powered medical information retrieval")
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.info("Medical Transcriptions Q&A System")
        
        st.header("📋 Sample Questions")
        samples = [
            "What are symptoms of diabetes?",
            "How is hypertension treated?",
            "What is coronary angiography?"
        ]
        for q in samples:
            if st.button(q, key=q):
                st.session_state.question = q
    
    # Initialize
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'question' not in st.session_state:
        st.session_state.question = ""
    
    # Load system
    with st.spinner("Loading..."):
        qa_chain = load_rag_system()
    
    if qa_chain is None:
        st.error("Failed to load system")
        st.stop()
    
    st.success("✅ System Ready!")
    
    # Input
    question = st.text_area(
        "Your question:",
        value=st.session_state.question,
        height=100
    )
    
    if st.session_state.question:
        st.session_state.question = ""
    
    if st.button("🚀 Get Answer", type="primary"):
        if question.strip():
            with st.spinner("Thinking..."):
                try:
                    response = qa_chain({"query": question})
                    st.session_state.history.insert(0, {
                        'question': question,
                        'answer': response['result'],
                        'sources': response['source_documents']
                    })
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Display history
    if st.session_state.history:
        st.header("💬 Results")
        for i, item in enumerate(st.session_state.history):
            with st.expander(f"Q: {item['question'][:60]}...", expanded=(i==0)):
                st.markdown(f"**Answer:**\n\n{item['answer']}")
                st.markdown("**Sources:**")
                for j, doc in enumerate(item['sources'][:2], 1):
                    st.text(f"{j}. {doc.metadata.get('medical_specialty', 'Unknown')}")

if __name__ == "__main__":
    main()