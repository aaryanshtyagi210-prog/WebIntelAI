import os
import json
from datetime import datetime
from dotenv import load_dotenv
from tavily import TavilyClient
from firecrawl import FirecrawlApp
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Initialize clients
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
firecrawl_app = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))

# LLM Setup (Groq)
llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.1,
    api_key=os.getenv("GROQ_API_KEY")
)

def discover_sources(query: str, max_results: int = 3) -> list:
    """Step 1: Uses Tavily to find relevant technical sources."""
    print(f"\n🔍 Searching for: '{query}'...")
    response = tavily_client.search(query=query, search_depth="advanced", max_results=max_results)
    urls = [result['url'] for result in response.get('results', [])]
    print(f"✅ Discovered {len(urls)} sources: {urls}")
    return urls

def extract_content(urls: list) -> list:
    """Step 2: Scrapes URLs and returns structured data to preserve metadata."""
    print("\n🕷️ Extracting clean markdown from sources...")
    scraped_data = []
    
    for url in urls:
        try:
            print(f"   -> Scraping {url}...")
            result = firecrawl_app.scrape(url, formats=['markdown'])
            
            if hasattr(result, 'markdown'):
                content = result.markdown or ''
            elif isinstance(result, dict):
                content = result.get('markdown', '')
            else:
                content = str(result)
            
            if content:
                scraped_data.append({"url": url, "content": content[:4000]})
                print(f"   ✅ Successfully scraped {url}")
            else:
                print(f"   ⚠️ Scraped {url} but content was empty.")
        except Exception as e:
            print(f"   ❌ Failed to scrape {url}: {e}")
            
    return scraped_data

def synthesize_report(query: str, scraped_data: list) -> str:
    """Step 3: Uses LangChain to generate a cited research report."""
    print("\n🧠 Synthesizing final research report...\n")
    
    if not scraped_data:
        return "No text could be extracted from the target sources to synthesize a report."
    
    context_string = ""
    for data in scraped_data:
        context_string += f"\n\n====================\nSOURCE: {data['url']}\n====================\n{data['content']}"
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert AI research assistant. 
        Write a comprehensive technical report answering the user's query based strictly on the provided SOURCE context.
        You must include inline citations using the SOURCE URLs provided."""),
        ("user", "Query: {query}\n\nContext:\n{context}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"query": query, "context": context_string})

def package_rag_data(query: str, scraped_data: list, output_filename: str = "rag_knowledge_pack.jsonl"):
    """Step 4: Chunks the text and exports it as a JSONL file with rich metadata."""
    print(f"\n📦 Packaging data into RAG chunks ({output_filename})...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    rag_records = []
    batch_id = "rag_run_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for doc_idx, data in enumerate(scraped_data):
        url = data['url']
        content = data['content']
        chunks = text_splitter.split_text(content)
        
        for chunk_idx, chunk_text in enumerate(chunks):
            record = {
                "document_id": f"{batch_id}_doc_{doc_idx}",
                "chunk_id": f"{batch_id}_doc_{doc_idx}_chunk_{chunk_idx}",
                "text": chunk_text,
                "metadata": {
                    "source_url": url,
                    "research_query": query,
                    "retrieved_at": datetime.now().isoformat(),
                    "chunking_strategy": "recursive_character_1000_150"
                }
            }
            rag_records.append(record)
            
    with open(output_filename, 'w', encoding='utf-8') as f:
        for record in rag_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            
    print(f"   ✅ Successfully exported {len(rag_records)} chunks to {output_filename}")
    return output_filename

# --- Main Execution ---
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🤖 Welcome to WebIntel AI Research Engine")
    print("Type 'exit' or 'quit' to stop the engine.")
    print("="*50)
    
    
    while True:
        user_query = input("\n👉 Aap kis topic par research karna chahte hain? (Type 'exit' to quit):\n> ")
        
        
        if user_query.strip().lower() in ['exit', 'quit']:
            print("👋 Exiting WebIntel AI. Have a great day!")
            break
            
        
        if not user_query.strip():
            print("⚠️ Koi query enter nahi ki gayi. Kripya koi topic type karein.")
            continue
            
        
        target_urls = discover_sources(user_query)
        
        if target_urls:
            extracted_data = extract_content(target_urls)
            report = synthesize_report(user_query, extracted_data)
            export_file = package_rag_data(user_query, extracted_data)
            
            print("\n" + "="*50)
            print("FINAL RESEARCH REPORT")
            print("="*50 + "\n")
            print(report)
            print("\n" + "="*50)
            print(f"RAG Data successfully saved to: {export_file}")
        else:
            print("No sources found to analyze. Please try a different query.")