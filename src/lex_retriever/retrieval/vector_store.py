import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from lex_retriever.ingestion.chunker import LegalChunker
import glob
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# Settings
DATA_PATH = "./data/raw/*.txt"
DB_PATH = "./data/chroma_db"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") 

def build_index():
    print("🚀 Starting Indexing Pipeline...")
    
    # 1. Initialize Tools
    chunker = LegalChunker()
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY) # Cheaper & Better than ada-002
    
    # 2. Process Files
    files = glob.glob(DATA_PATH)
    all_documents = []
    
    print(f"📂 Found {len(files)} contracts to index.")
    
    for file_path in tqdm(files):
        # A. Chunk the file using your custom logic
        raw_chunks = chunker.chunk_file(file_path)
        
        # B. Convert to LangChain 'Document' format
        # We store the "Source File" in metadata so we can cite it later
        file_name = os.path.basename(file_path)
        
        for chunk in raw_chunks:
            doc = Document(
                page_content=chunk['text'],
                metadata={"source": file_name, "chunk_len": len(chunk['text'])}
            )
            all_documents.append(doc)

    print(f"🧩 Created {len(all_documents)} semantic chunks.")

    # 3. Ingest into ChromaDB
    # batch_size limit helps prevent timeouts
    print("💾 Saving to Vector Database...")
    vectorstore = Chroma.from_documents(
        documents=all_documents,
        embedding=embedding_model,
        persist_directory=DB_PATH
    )
    print(f"✅ Indexing Complete! DB saved to {DB_PATH}")

if __name__ == "__main__":
    build_index()