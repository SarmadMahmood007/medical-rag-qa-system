"""
Evaluation Script for Medical RAG System
Evaluates the system on 30+ medical queries with metrics
"""

import os
import json
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import time

load_dotenv()

# Test questions covering different medical specialties
TEST_QUESTIONS = [
    # Cardiology
    "What are the symptoms of a heart attack?",
    "How is hypertension diagnosed and treated?",
    "Explain the procedure for coronary angiography",
    "What are the causes of atrial fibrillation?",
    
    # Diabetes/Endocrinology
    "What are the symptoms and treatment of diabetes?",
    "How is blood sugar managed in diabetic patients?",
    "What is the difference between Type 1 and Type 2 diabetes?",
    
    # Orthopedics
    "Describe the knee replacement surgery procedure",
    "What are common treatments for arthritis?",
    "How is a hip fracture treated?",
    
    # Gastroenterology
    "What causes stomach ulcers?",
    "How is GERD diagnosed and managed?",
    "Explain the colonoscopy procedure",
    
    # Neurology
    "What are the symptoms of a stroke?",
    "How is epilepsy treated?",
    "What causes migraines?",
    
    # Pulmonology
    "What are the symptoms of pneumonia?",
    "How is asthma managed?",
    "Explain COPD treatment options",
    
    # General Surgery
    "What is involved in appendix removal surgery?",
    "How is a hernia repaired?",
    "Describe gallbladder removal procedure",
    
    # Dermatology
    "What are common skin cancer types?",
    "How is eczema treated?",
    
    # Oncology
    "What are chemotherapy side effects?",
    "How is breast cancer diagnosed?",
    
    # Pediatrics
    "What vaccines are required for children?",
    "How is childhood asthma managed?",
    
    # General Medicine
    "What causes high cholesterol?",
    "How is anemia diagnosed?",
    "What are symptoms of thyroid problems?",
]

class RAGEvaluator:
    """Evaluation system for RAG performance"""
    
    def __init__(self):
        """Initialize the evaluator"""
        print("🔧 Initializing RAG Evaluator...")
        
        # Load embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name='all-MiniLM-L6-v2',
            model_kwargs={'device': 'cpu'}
        )
        
        try:
            self.vectorstore=FAISS.load_local(
                'vector_store',
                self.embedding,
                allow_dangerous_deserialization=True
            )

        except TypeError:
            self.vectorstore=FAISS.load_local(
                'vector_store',
                self.embeddings
            )
        # Load vector store
        self.vectorstore = FAISS.load_local(
            'vector_store',
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        
        # Initialize Gemini
        self.llm = ChatGoogleGenerativeAI(
            model="models/gemini-1.5-flash",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.3,
            convert_system_message_to_human=True
        )
        
        # Create prompt
        template = """You are a medical assistant. Use the context to answer accurately.

Context:
{context}

Question: {question}

Provide a clear, professional answer based on the context.

Answer:"""
        
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])
        
        # Create QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 4}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        
        print("✅ Evaluator initialized!\n")
    
    def evaluate_single_query(self, question):
        """Evaluate a single query"""
        start_time = time.time()
        
        try:
            response = self.qa_chain({"query": question})
            response_time = time.time() - start_time
            
            answer = response['result']
            sources = response['source_documents']
            
            # Calculate metrics
            metrics = {
                'question': question,
                'answer': answer,
                'answer_length': len(answer.split()),
                'response_time': round(response_time, 2),
                'num_sources': len(sources),
                'sources_retrieved': [
                    {
                        'specialty': doc.metadata.get('medical_specialty', 'Unknown'),
                        'relevance_score': 'Retrieved'
                    }
                    for doc in sources
                ],
                'has_medical_terms': self._contains_medical_terms(answer),
                'answer_coherence': self._assess_coherence(answer),
                'status': 'success'
            }
            
        except Exception as e:
            metrics = {
                'question': question,
                'answer': None,
                'error': str(e),
                'status': 'failed'
            }
        
        return metrics
    
    def _contains_medical_terms(self, text):
        """Check if answer contains medical terminology"""
        medical_indicators = [
            'treatment', 'diagnosis', 'symptoms', 'procedure', 'medication',
            'patient', 'therapy', 'disease', 'condition', 'medical'
        ]
        return any(term in text.lower() for term in medical_indicators)
    
    def _assess_coherence(self, text):
        """Simple coherence assessment"""
        if len(text.split()) < 20:
            return "Low"
        elif len(text.split()) < 100:
            return "Medium"
        else:
            return "High"
    
    def run_evaluation(self, questions=TEST_QUESTIONS):
        """Run full evaluation"""
        print("=" * 80)
        print("🧪 STARTING EVALUATION")
        print("=" * 80)
        print(f"Total questions: {len(questions)}\n")
        
        results = []
        
        for i, question in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] Evaluating: {question[:60]}...")
            metrics = self.evaluate_single_query(question)
            results.append(metrics)
            time.sleep(1)  # Rate limiting
        
        return results
    
    def generate_report(self, results, output_file='evaluation_report.json'):
        """Generate evaluation report"""
        print("\n" + "=" * 80)
        print("📊 GENERATING REPORT")
        print("=" * 80)
        
        # Calculate statistics
        successful = [r for r in results if r['status'] == 'success']
        
        stats = {
            'total_queries': len(results),
            'successful_queries': len(successful),
            'failed_queries': len(results) - len(successful),
            'success_rate': f"{(len(successful)/len(results)*100):.1f}%",
            'avg_response_time': f"{sum(r['response_time'] for r in successful) / len(successful):.2f}s" if successful else "N/A",
            'avg_answer_length': f"{sum(r['answer_length'] for r in successful) / len(successful):.0f} words" if successful else "N/A",
            'avg_sources_per_query': f"{sum(r['num_sources'] for r in successful) / len(successful):.1f}" if successful else "N/A",
            'medical_terminology_usage': f"{sum(1 for r in successful if r['has_medical_terms']) / len(successful) * 100:.1f}%" if successful else "N/A"
        }
        
        # Compile full report
        report = {
            'evaluation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'summary_statistics': stats,
            'detailed_results': results
        }
        
        # Save report
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Create CSV for easy viewing
        df = pd.DataFrame(successful)
        df.to_csv('evaluation_results.csv', index=False)
        
        print("\n📈 EVALUATION SUMMARY:")
        print("-" * 80)
        for key, value in stats.items():
            print(f"{key.replace('_', ' ').title()}: {value}")
        
        print(f"\n💾 Reports saved:")
        print(f"   - {output_file}")
        print(f"   - evaluation_results.csv")
        
        return report

def main():
    """Run evaluation"""
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Run evaluation
    results = evaluator.run_evaluation()
    
    # Generate report
    report = evaluator.generate_report(results)
    
    print("\n" + "=" * 80)
    print("✅ EVALUATION COMPLETE!")
    print("=" * 80)

if __name__ == "__main__":
    main()