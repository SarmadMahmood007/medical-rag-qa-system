"""
Medical Transcriptions Dataset Preprocessing
This script loads, cleans, and prepares the medical transcriptions dataset
"""

import pandas as pd
import re
from tqdm import tqdm
import os

def clean_text(text):
    """Clean and normalize text"""
    if pd.isna(text):
        return ""
    
    # Convert to string
    text = str(text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep medical terms
    text = re.sub(r'[^\w\s\-\.\,\:\;\(\)]', '', text)
    
    return text.strip()

def load_and_explore_data(csv_path):
    """Load and explore the dataset"""
    print("📊 Loading dataset...")
    df = pd.read_csv(csv_path)
    
    print(f"\n✅ Loaded {len(df)} records")
    print(f"\n📋 Columns: {df.columns.tolist()}")
    print(f"\n🔍 Data Types:\n{df.dtypes}")
    print(f"\n📈 Missing Values:\n{df.isnull().sum()}")
    print(f"\n👀 First row sample:\n{df.head(1)}")
    
    return df

def preprocess_medical_data(df):
    """Preprocess and clean the medical transcriptions"""
    print("\n🧹 Preprocessing data...")
    
    # Create a copy
    df_clean = df.copy()
    
    # Fill missing values
    df_clean['description'] = df_clean['description'].fillna('')
    df_clean['medical_specialty'] = df_clean['medical_specialty'].fillna('Unknown')
    df_clean['transcription'] = df_clean['transcription'].fillna('')
    df_clean['keywords'] = df_clean['keywords'].fillna('')
    
    # Clean text columns
    print("   Cleaning text fields...")
    df_clean['description'] = df_clean['description'].apply(clean_text)
    df_clean['transcription'] = df_clean['transcription'].apply(clean_text)
    df_clean['keywords'] = df_clean['keywords'].apply(clean_text)
    
    # Remove rows with empty transcriptions (main content)
    df_clean = df_clean[df_clean['transcription'].str.len() > 100]
    
    # Create a combined text field for better context
    df_clean['full_text'] = (
        "Medical Specialty: " + df_clean['medical_specialty'] + "\n" +
        "Description: " + df_clean['description'] + "\n" +
        "Keywords: " + df_clean['keywords'] + "\n" +
        "Transcription: " + df_clean['transcription']
    )
    
    # Add metadata
    df_clean['doc_id'] = range(len(df_clean))
    df_clean['text_length'] = df_clean['full_text'].str.len()
    
    print(f"\n✅ Cleaned dataset: {len(df_clean)} records")
    print(f"   Average text length: {df_clean['text_length'].mean():.0f} characters")
    
    return df_clean

def create_chunks(df, chunk_size=1000, chunk_overlap=200):
    """
    Split documents into chunks for better retrieval
    chunk_size: characters per chunk
    chunk_overlap: overlapping characters between chunks
    """
    print(f"\n✂️ Creating chunks (size={chunk_size}, overlap={chunk_overlap})...")
    
    chunks_data = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        text = row['full_text']
        
        # Split into chunks
        for i in range(0, len(text), chunk_size - chunk_overlap):
            chunk_text = text[i:i + chunk_size]
            
            if len(chunk_text.strip()) < 100:  # Skip very small chunks
                continue
            
            chunks_data.append({
                'chunk_id': f"{row['doc_id']}_chunk_{i//chunk_size}",
                'doc_id': row['doc_id'],
                'chunk_text': chunk_text,
                'medical_specialty': row['medical_specialty'],
                'description': row['description'],
                'keywords': row['keywords']
            })
    
    chunks_df = pd.DataFrame(chunks_data)
    print(f"✅ Created {len(chunks_df)} chunks from {len(df)} documents")
    
    return chunks_df

def save_processed_data(df_clean, chunks_df, output_dir='processed_data'):
    """Save processed dataframes"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save cleaned full documents
    df_clean.to_csv(f'{output_dir}/cleaned_documents.csv', index=False)
    print(f"\n💾 Saved cleaned documents to {output_dir}/cleaned_documents.csv")
    
    # Save chunks
    chunks_df.to_csv(f'{output_dir}/document_chunks.csv', index=False)
    print(f"💾 Saved chunks to {output_dir}/document_chunks.csv")
    
    # Save statistics
    stats = {
        'total_documents': len(df_clean),
        'total_chunks': len(chunks_df),
        'avg_chunk_length': chunks_df['chunk_text'].str.len().mean(),
        'specialties': df_clean['medical_specialty'].value_counts().to_dict()
    }
    
    pd.DataFrame([stats]).to_json(f'{output_dir}/statistics.json', indent=2)
    print(f"📊 Saved statistics to {output_dir}/statistics.json")

def main():
    """Main preprocessing pipeline"""
    print("=" * 60)
    print("🏥 MEDICAL RAG - DATA PREPROCESSING")
    print("=" * 60)
    
    # Step 1: Load data
    csv_path = 'mtsamples.csv'  # Update this path to your dataset
    df = load_and_explore_data(csv_path)
    
    # Step 2: Clean and preprocess
    df_clean = preprocess_medical_data(df)
    
    # Step 3: Create chunks
    chunks_df = create_chunks(df_clean, chunk_size=1000, chunk_overlap=200)
    
    # Step 4: Save processed data
    save_processed_data(df_clean, chunks_df)
    
    print("\n" + "=" * 60)
    print("✅ PREPROCESSING COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Review the processed data in 'processed_data/' folder")
    print("2. Run '2_create_vector_store.py' to create embeddings")

if __name__ == "__main__":
    main()