from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# Import your core engine functions
from core_engine import discover_sources, extract_content, synthesize_report, package_rag_data

# Initialize FastAPI app
app = FastAPI(
    title="WebIntel AI Backend",
    description="API for the autonomous research and RAG packaging engine.",
    version="1.0.0"
)

# ==========================================
# 1. Pydantic Models (Data Validation)
# ==========================================
# Yeh define karta hai ki user se API kya receive karegi
class ResearchRequest(BaseModel):
    query: str
    max_results: int = 3

# Yeh define karta hai ki API wapas kya bhejegi
class ResearchResponse(BaseModel):
    query: str
    report: str
    sources_used: List[str]
    rag_file_path: str

# ==========================================
# 2. The API Endpoints
# ==========================================
@app.get("/")
def home():
    return {"message": "Welcome to WebIntel AI API. Visit /docs to test the endpoints."}

@app.post("/research", response_model=ResearchResponse)
def run_research(request: ResearchRequest):
    """
    Takes a research query, runs the WebIntel pipeline, and returns the report and RAG data.
    """
    print(f"\n🚀 [API] Received research request for: {request.query}")
    
    try:
        # Step 1: Search
        target_urls = discover_sources(request.query, max_results=request.max_results)
        if not target_urls:
            raise HTTPException(status_code=404, detail="No relevant sources found for this query.")
        
        # Step 2: Extract
        extracted_data = extract_content(target_urls)
        if not extracted_data:
            raise HTTPException(status_code=500, detail="Found sources, but failed to extract content.")
            
        # Step 3: Synthesize
        report = synthesize_report(request.query, extracted_data)
        
        # Step 4: Package RAG
        export_file = package_rag_data(request.query, extracted_data)
        
        # Format the final response
        return ResearchResponse(
            query=request.query,
            report=report,
            sources_used=[data["url"] for data in extracted_data],
            rag_file_path=export_file
        )
        
    except Exception as e:
        # Agar pipeline mein koi bhi error aaye toh 500 status ke sath frontend ko bata do
        raise HTTPException(status_code=500, detail=f"Pipeline Error: {str(e)}")

# ==========================================
# 3. Server Runner
# ==========================================
if __name__ == "__main__":
    import uvicorn
    # 'api:app' ka matlab hai api.py file ke andar jo 'app' variable hai usko run karo
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)