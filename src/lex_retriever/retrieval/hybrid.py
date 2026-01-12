import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
import dotenv

dotenv.load_dotenv()
# Configuration
DB_PATH = "./data/chroma_db"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class LexRetriever:
    def __init__(self):
        print("⚙️ Initializing Hybrid Retriever...")
        
        # 1. Load the Vector Database (Semantic Search)
        self.embedding_model = OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
        self.vectorstore = Chroma(
            persist_directory=DB_PATH, 
            embedding_function=self.embedding_model
        )
        self.vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})

        # 2. Build the Keyword Database (BM25)
        # Note: In production, you'd save this index to disk too. 
        # For this demo, we rebuild it in memory from the chunks (fast for <10k docs)
        print("   Building BM25 Index (Keyword Search)...")
        all_docs = self.vectorstore.get()["documents"] # Fetch all raw text
        # We need to recreate Document objects for BM25
        from langchain_core.documents import Document
        # Fetch metadata to keep the link to the original file
        all_metadatas = self.vectorstore.get()["metadatas"]
        
        doc_objects = [
            Document(page_content=txt, metadata=md) 
            for txt, md in zip(all_docs, all_metadatas)
        ]
        
        self.bm25_retriever = BM25Retriever.from_documents(doc_objects)
        self.bm25_retriever.k = 5

        # 3. Create the Ensemble (Hybrid)
        # Weights: 0.5 for Keywords, 0.5 for Semantics (Balanced)
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[0.5, 0.5]
        )
        print("✅ Hybrid Retriever Ready.")

    def search(self, query: str):
        """
        Performs the Hybrid Search and returns top documents.
        """
        docs = self.ensemble_retriever.invoke(query)
        return docs

# Quick Test Block
if __name__ == "__main__":
    retriever = LexRetriever()
    
    # Test Query: A mix of specific keywords and general concepts
    query = "What is the expiration date of the Distributor Agreement?"
    
    results = retriever.search(query)
    
    print(f"\n🔍 Query: {query}")
    print(f"📄 Found {len(results)} relevant clauses:\n")
    
    for i, doc in enumerate(results):
        source = doc.metadata.get('source', 'Unknown')
        print(f"--- Result {i+1} (Source: {source}) ---")
        print(doc.page_content[:200] + "...\n")