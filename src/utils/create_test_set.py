import json
from datasets import load_dataset

def create_gold_test_set():
    print("🧪 Generatng 'Golden' Test Set (The Exam)...")
    
    # Load the same dataset
    dataset = load_dataset("theatticusproject/cuad-qa", split="train", trust_remote_code=True)
    
    test_cases = []
    seen_questions = set()
    
    for row in dataset:
        # 1. Get the Question and the Ground Truth Answer
        question = row['question']
        answers = row['answers']['text'] # This is a list of correct answers
        title = row['title']
        
        # Skip if there is no answer (some rows are empty)
        if not answers:
            continue
            
        # Deduplicate identical questions
        if question in seen_questions:
            continue
            
        # 2. Format it for Evaluation
        # We only take questions for contracts we actually saved? 
        # For now, let's just grab the first 50 valid questions.
        test_cases.append({
            "query": question,
            "ground_truth": answers[0], # The main correct answer
            "expected_source": title    # Used to check if we found the right doc
        })
        
        seen_questions.add(question)
        
        if len(test_cases) >= 50:
            break
            
    # 3. Save to JSON
    output_path = "./data/test_set.json"
    with open(output_path, "w") as f:
        json.dump(test_cases, f, indent=2)
        
    print(f"✅ Saved {len(test_cases)} test questions to {output_path}")
    print("   (Use this file later to grade your RAG pipeline)")

if __name__ == "__main__":
    create_gold_test_set()