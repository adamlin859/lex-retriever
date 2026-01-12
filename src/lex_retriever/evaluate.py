import json
import os
import pandas as pd
from datasets import Dataset 
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from lex_retriever.generation import LegalRAG
import dotenv

dotenv.load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def run_evaluation():
    print("⚖️ Starting RAG Evaluation Pipeline...")
    
    # 1. Load the "Exam" (Test Set)
    with open("./data/test_set.json", "r") as f:
        test_data = json.load(f)
    
    # Limit to first 5 questions for quick testing (running 50+ costs $$)
    test_data = test_data[:5] 
    print(f"   Loaded {len(test_data)} test cases.")

    # 2. Initialize your RAG System
    rag_system = LegalRAG()
    
    # 3. Generate Answers
    print("   Running RAG on test questions (this takes time)...")
    
    questions = []
    ground_truths = []
    generated_answers = []
    retrieved_contexts = []
    
    for case in test_data:
        query = case['query']
        truth = case['ground_truth']
        
        # Ask our system
        answer, docs = rag_system.ask(query)
        
        # Prepare data for Ragas
        questions.append(query)
        ground_truths.append(truth)
        generated_answers.append(answer)
        # Ragas expects a list of strings for context
        retrieved_contexts.append([doc.page_content for doc in docs])

    # 4. Format Data for Ragas
    data_dict = {
        "question": questions,
        "answer": generated_answers,
        "contexts": retrieved_contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data_dict)

    # 5. Run Grading
    print("   Calculating Metrics (Grading the AI)...")
    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,       # Did the AI lie?
            answer_relevancy,   # Did it answer the actual question?
            context_precision,  # Did the retrieval find relevant stuff?
            context_recall,     # Did it find ALL the relevant stuff?
        ],
    )

    # 6. Save Report
    print("\n🏆 EVALUATION REPORT 🏆")
    print(results)
    
    df = results.to_pandas()
    df.to_csv("evaluation_report.csv", index=False)
    print("   Detailed report saved to 'evaluation_report.csv'")

if __name__ == "__main__":
    run_evaluation()