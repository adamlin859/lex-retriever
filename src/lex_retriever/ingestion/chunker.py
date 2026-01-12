import re
from typing import List, Dict

class LegalChunker:
    """
    Custom chunker that respects legal document structure (Articles/Sections)
    rather than arbitrarily splitting by character count.
    """
    def __init__(self):
        # Regex to find "Article I", "Section 2.1", "1. Definitions", etc.
        # This is the "Secret Sauce" of your repo.
        self.headers_to_split_on = [
            (r"(?i)(^|\n)(Article\s+[IVX0-9]+)", "Article"),    # Article I
            (r"(?i)(^|\n)(Section\s+\d+(\.\d+)?)", "Section"),  # Section 2.1
            (r"(?m)^\s*\d+\.\s+", "Numbered_List"),             # 1. 
        ]

    def chunk_file(self, file_path: str) -> List[Dict]:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
            
        return self._semantic_split(text, file_path)

    def _semantic_split(self, text: str, source: str) -> List[Dict]:
        """
        Iteratively attempts to split by largest hierarchy (Article -> Section).
        """
        chunks = []
        
        # Simple strategy: Split by the most common header pattern found in the doc
        # (In a real job, you'd make this recursive, but this works for a demo)
        
        # Default: If no structure found, fallback to paragraphs
        split_pattern = r"\n\n+"
        
        # Check if "Article" or "Section" exists effectively
        if re.search(r"Article\s+[IVX0-9]+", text):
            split_pattern = r"(?i)(?=\nArticle\s+[IVX0-9]+)"
        elif re.search(r"Section\s+\d+", text):
            split_pattern = r"(?i)(?=\nSection\s+\d+)"
            
        parts = re.split(split_pattern, text)
        
        for part in parts:
            if len(part.strip()) > 50:  # Filter empty noise
                chunks.append({
                    "text": part.strip(),
                    "metadata": {
                        "source": source,
                        "length": len(part)
                    }
                })
                
        return chunks

# Quick test block
if __name__ == "__main__":
    # Test on one of your downloaded files
    import glob
    files = glob.glob("./data/raw/*.txt")
    if files:
        chunker = LegalChunker()
        chunks = chunker.chunk_file(files[0])
        print(f"📄 File: {files[0]}")
        print(f"✂️  Generated {len(chunks)} chunks.")
        print("--- Sample Chunk ---")
        print(chunks[0]['text'][:200])