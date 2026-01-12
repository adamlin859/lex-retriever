import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from lex_retriever.retrieval.hybrid import LexRetriever
import dotenv

dotenv.load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class LegalRAG:
    def __init__(self):
        print("⚖️ Initializing Legal RAG Agent...")
        
        # 1. Load the Hybrid Retriever we built earlier
        self.retriever_engine = LexRetriever()
        
        # 2. Setup the LLM (Temperature=0 for maximum factual consistency)
        self.llm = ChatOpenAI(
            model="gpt-4o-mini", 
            temperature=0,
            openai_api_key=OPENAI_API_KEY
        )
        
        # 3. The "Senior Engineer" Prompt
        # We explicitly instruct it to cite sources and say "I don't know" if unsure.
        self.prompt = ChatPromptTemplate.from_template("""
            You are a senior legal analyst assisting a lawyer. 
            Use the following context (Legal Clauses) to answer the user's question.
            
            STRICT RULES:
            1. Answer ONLY based on the context provided. Do not use outside knowledge.
            2. If the answer is not in the context, say "The provided documents do not contain this information."
            3. Cite the 'Source' metadata for every claim you make. (e.g., [Source: Distributor-Agreement.txt]).
            
            <context>
            {context}
            </context>

            Question: {question}
            
            Answer:
        """)

    def _format_docs(self, docs):
        """
        Formats retrieved documents into a clean string for the LLM.
        Includes Source Metadata for citation.
        """
        formatted_docs = []
        for doc in docs:
            source = doc.metadata.get('source', 'Unknown')
            content = doc.page_content.replace("\n", " ")
            formatted_docs.append(f"SOURCE: {source}\nCONTENT: {content}\n")
        return "\n---\n".join(formatted_docs)

    def ask(self, query: str):
        """
        End-to-End Pipeline: Query -> Hybrid Search -> Prompt -> Answer
        """
        # 1. Retrieve
        print(f"🔎 Searching for: '{query}'...")
        docs = self.retriever_engine.search(query)
        
        if not docs:
            return "No relevant documents found."

        # 2. Generate
        # We manually construct the chain to keep full control over data flow
        context_str = self._format_docs(docs)
        
        chain = self.prompt | self.llm | StrOutputParser()
        
        response = chain.invoke({
            "context": context_str, 
            "question": query
        })
        
        return response, docs

# Quick Test
if __name__ == "__main__":
    rag = LegalRAG()
    
    # Test Question from the CUAD dataset
    test_q = "What is the renewal notice period for the agreement?"
    
    answer, sources = rag.ask(test_q)
    
    print("\n📝 FINAL ANSWER:\n")
    print(answer)
    print("\n------------------------------------------------")
    print(f"📚 Based on {len(sources)} retrieved clauses.")