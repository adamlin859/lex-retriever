import os
from datasets import load_dataset

# Configuration
OUTPUT_DIR = "./data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def download_cuad_contracts():
    print("⏳ Streaming CUAD-QA dataset...")
    
    try:
        dataset = load_dataset(
            "theatticusproject/cuad-qa", 
            split="train", 
            trust_remote_code=True
        )
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return

    seen_titles = set()
    saved_count = 0
    
    print("   Processing contracts (deduplicating)...")
    
    for row in dataset:
        title = row['title']
        
        if title in seen_titles:
            continue
            
        context = row['context']
        
        clean_title = "".join(x for x in title if x.isalnum() or x in " -_").strip()
        filename = f"{OUTPUT_DIR}/{clean_title}.txt"
        
        with open(filename, "w", encoding="utf-8") as f:
            f.write(context)
            
        seen_titles.add(title)
        saved_count += 1
        print(f"   [Saved] {clean_title}")
        
        if saved_count >= 50:
            break
            
    print(f"✅ Successfully saved {saved_count} unique contracts to {OUTPUT_DIR}")

if __name__ == "__main__":
    download_cuad_contracts()