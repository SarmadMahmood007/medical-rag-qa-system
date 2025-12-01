"""
Vector Store Creation using FAISS
This script creates embeddings and builds a FAISS vector database
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document
from tqdm import tqdm
import pickle
import os

def load_chunks(chunks_path='processed_data/document_chunks.csv'):
    """Load preprocessed chunks"""
    print("📂 Loading document chunks...")
    df = pd.read_csv(chunks_path)
    print(f"✅ Loaded {len(df)} chunks")
    return df

def create_langchain_documents(chunks_df):
    """Convert chunks to LangChain Document objects"""
    print("\n📄 Creating LangChain documents...")
    
    documents = []
    for idx, row in tqdm(chunks_df.iterrows(), total=len(chunks_df)):
        # Create metadata
        metadata = {
            'chunk_id': row['chunk_id'],
            'doc_id': row['doc_id'],
            'medical_specialty': row['medical_specialty'],
            'description': row['description'],
            'keywords': row['keywords']
        }
        
        # Create Document object
        doc = Document(
            page_content=row['chunk_text'],
            metadata=metadata
        )
        documents.append(doc)
    
    print(f"✅ Created {len(documents)} LangChain documents")
    return documents

def create_faiss_vectorstore(documents, embeddings_model='all-MiniLM-L6-v2'):
    """
    Create FAISS vector store with embeddings
    
    Recommended embedding models:
    - 'all-MiniLM-L6-v2': Fast, 384 dimensions (good for quick prototyping)
    - 'all-mpnet-base-v2': Better quality, 768 dimensions
    - 'sentence-transformers/all-MiniLM-L12-v2': Balanced
    """
    print(f"\n🧠 Creating embeddings using {embeddings_model}...")
    
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=embeddings_model,
        model_kwargs={'device': 'cpu'},  # Change to 'cuda' if using GPU
        encode_kwargs={'normalize_embeddings': True}
    )
    
    print("🔨 Building FAISS vector store...")
    print("   This may take 5-10 minutes depending on dataset size...")
    
    # Create FAISS vector store
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )
    
    print("✅ FAISS vector store created successfully!")
    return vectorstore, embeddings

def save_vectorstore(vectorstore, embeddings, output_dir='vector_store'):
    """Save the vector store and embeddings"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save FAISS index
    print(f"\n💾 Saving vector store to {output_dir}...")
    vectorstore.save_local(output_dir)
    
    print("✅ Vector store saved successfully!")
    print(f"   Location: {output_dir}/")

def test_vectorstore(vectorstore):
    """Test the vector store with sample queries"""
    print("\n🧪 Testing vector store with sample queries...")
    
    test_queries = [
        "diabetes treatment",
        "heart surgery procedure",
        "chest pain symptoms",
        "blood pressure medication"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        results = vectorstore.similarity_search(query, k=2)
        
        for i, doc in enumerate(results, 1):
            print(f"\n   Result {i}:")
            print(f"   Specialty: {doc.metadata['medical_specialty']}")
            print(f"   Content preview: {doc.page_content[:150]}...")

def main():
    """Main vector store creation pipeline"""
    print("=" * 60)
    print("🗄️ MEDICAL RAG - VECTOR STORE CREATION")
    print("=" * 60)
    
    # Step 1: Load chunks
    chunks_df = load_chunks()
    
    # Step 2: Create LangChain documents
    documents = create_langchain_documents(chunks_df)
    
    # Step 3: Create FAISS vector store
    vectorstore, embeddings = create_faiss_vectorstore(
        documents,
        embeddings_model='all-MiniLM-L6-v2'  # Change if needed
    )
    
    # Step 4: Save vector store
    save_vectorstore(vectorstore, embeddings)
    
    # Step 5: Test the vector store
    test_vectorstore(vectorstore)
    
    print("\n" + "=" * 60)
    print("✅ VECTOR STORE CREATION COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Set up your Gemini API key in .env file")
    print("2. Run '3_rag_pipeline.py' to test the RAG system")

if __name__ == "__main__":
    main()