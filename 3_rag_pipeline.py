"""
RAG Pipeline with Gemini API - V3 with Direct API Integration
This version uses the newer google-generativeai library directly
"""

import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai

# Load environment variables
load_dotenv()

class MedicalRAGSystem:
    """Complete RAG system for medical QA using direct Gemini API"""
    
    def __init__(self, vector_store_path='vector_store', embeddings_model='all-MiniLM-L6-v2'):
        """Initialize the RAG system"""
        print("🚀 Initializing Medical RAG System...")
        
        # Load embeddings
        print("   Loading embeddings...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embeddings_model,
            model_kwargs={'device': 'cpu'}
        )
        
        # Load vector store with error handling
        print("   Loading vector store...")
        try:
            self.vectorstore = FAISS.load_local(
                vector_store_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        except TypeError:
            print("   (Using compatibility mode)")
            self.vectorstore = FAISS.load_local(
                vector_store_path,
                self.embeddings
            )
        
        # Initialize Gemini with new API
        print("   Initializing Gemini API...")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file!")
        
        genai.configure(api_key=api_key)
        
        # Try different model names
        try:
            self.model = genai.GenerativeModel('gemini-1.5-flash')
            print("   ✓ Using gemini-1.5-flash")
        except:
            try:
                self.model = genai.GenerativeModel('gemini-1.5-pro')
                print("   ✓ Using gemini-1.5-pro")
            except:
                try:
                    self.model = genai.GenerativeModel('gemini-pro')
                    print("   ✓ Using gemini-pro")
                except Exception as e:
                    print(f"   ✗ Error: {e}")
                    print("   Available models:")
                    for m in genai.list_models():
                        if 'generateContent' in m.supported_generation_methods:
                            print(f"     - {m.name}")
                    raise
        
        print("✅ RAG System initialized successfully!\n")
    
    def create_prompt(self, question, context_docs):
        """Create a prompt with context"""
        context = "\n\n".join([doc.page_content for doc in context_docs])
        
        prompt = f"""You are a knowledgeable medical assistant. Use the following context from medical transcriptions to answer the question accurately and professionally.

Context from Medical Records:
{context}

Question: {question}

Instructions:
1. Provide a clear, evidence-based answer using the context provided
2. Cite the relevant medical specialty when available
3. Maintain a professional medical tone
4. Include relevant medical terms when appropriate
5. If the context doesn't fully answer the question, state what information is available

Answer:"""
        
        return prompt
    
    def query(self, question):
        """Query the RAG system"""
        print(f"🔍 Processing query: {question}")
        
        # Retrieve relevant documents
        docs = self.vectorstore.similarity_search(question, k=4)
        
        # Create prompt with context
        prompt = self.create_prompt(question, docs)
        
        # Generate response
        try:
            response = self.model.generate_content(prompt)
            answer = response.text
        except Exception as e:
            answer = f"Error generating response: {e}"
        
        # Prepare result
        result = {
            'question': question,
            'answer': answer,
            'sources': []
        }
        
        # Add source information
        for doc in docs:
            result['sources'].append({
                'specialty': doc.metadata.get('medical_specialty', 'Unknown'),
                'description': doc.metadata.get('description', 'N/A'),
                'content_preview': doc.page_content[:200] + "..."
            })
        
        return result
    
    def query_with_display(self, question):
        """Query and display formatted results"""
        result = self.query(question)
        
        print("\n" + "=" * 80)
        print(f"❓ QUESTION: {result['question']}")
        print("=" * 80)
        print(f"\n💡 ANSWER:\n{result['answer']}")
        print("\n" + "-" * 80)
        print("📚 SOURCES:")
        print("-" * 80)
        
        for i, source in enumerate(result['sources'], 1):
            print(f"\n{i}. Medical Specialty: {source['specialty']}")
            print(f"   Description: {source['description']}")
            print(f"   Content: {source['content_preview']}")
        
        print("\n" + "=" * 80 + "\n")
        
        return result

def test_api_key():
    """Test if API key works and show available models"""
    print("🔍 Testing API Key and Available Models...")
    print("-" * 80)
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY not found in .env file!")
        return False
    
    try:
        genai.configure(api_key=api_key)
        print("✅ API Key configured successfully")
        print("\n📋 Available Gemini Models:")
        
        for model in genai.list_models():
            if 'generateContent' in model.supported_generation_methods:
                print(f"   ✓ {model.name}")
        
        print("\n" + "-" * 80)
        return True
    except Exception as e:
        print(f"❌ API Key Error: {e}")
        print("\n💡 Get a new API key:")
        print("   1. Go to: https://aistudio.google.com/app/apikey")
        print("   2. Click 'Create API Key'")
        print("   3. Copy the key")
        print("   4. Update .env file with: GEMINI_API_KEY=your_new_key")
        return False

def main():
    """Test the RAG system"""
    print("=" * 80)
    print("🏥 MEDICAL RAG SYSTEM - INTERACTIVE TESTING V3")
    print("=" * 80 + "\n")
    
    # First test API key
    if not test_api_key():
        return
    
    print()
    
    # Initialize RAG system
    try:
        rag = MedicalRAGSystem()
    except Exception as e:
        print(f"\n❌ ERROR initializing system: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure vector_store/ folder exists")
        print("2. Check that .env file has valid GEMINI_API_KEY")
        print("3. Try getting a new API key from Google AI Studio")
        return
    
    # Test queries
    test_questions = [
        "What are the symptoms of diabetes?",
        "How is hypertension treated?",
        "What procedures are done for heart conditions?"
    ]
    
    print("📝 Running test queries...\n")
    
    for question in test_questions:
        try:
            result = rag.query_with_display(question)
        except Exception as e:
            print(f"❌ Error processing question: {e}\n")
    
    # Interactive mode
    print("\n" + "=" * 80)
    print("🎯 INTERACTIVE MODE")
    print("=" * 80)
    print("Ask your medical questions (type 'quit' to exit)")
    
    while True:
        user_question = input("\n❓ Your question: ").strip()
        
        if user_question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Thank you for using Medical RAG System!")
            break
        
        if not user_question:
            print("⚠️ Please enter a valid question.")
            continue
        
        try:
            rag.query_with_display(user_question)
        except Exception as e:
            print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()