import streamlit as st
import os
from core_engine import discover_sources, extract_content, synthesize_report, package_rag_data

# --- Page Configuration ---
st.set_page_config(
    page_title="WebIntel AI", 
    page_icon="🤖", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        font-weight: 700;
        margin-bottom: 0rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #64748B;
        margin-bottom: 2rem;
    }
    .report-box {
        background-color: #F8FAFC;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
    }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/11526/11526685.png", width=80)
    st.markdown("## WebIntel AI")
    st.markdown("Your autonomous research agent and RAG knowledge builder.")
    st.divider()
    st.markdown("**Powered by:**")
    st.markdown("- 🧠 Groq (Qwen 2.5)")
    st.markdown("- 🔍 Tavily Search")
    st.markdown("- 🕷️ Firecrawl Extraction")
    
    st.divider()
    st.caption("© 2026 WebIntel Team")

# --- Main Interface ---
st.markdown('<p class="main-header">🤖 WebIntel AI Research Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">From search query to ready-to-use RAG Knowledge Base in one click.</p>', unsafe_allow_html=True)

# Input Section with Columns for better layout
col1, col2 = st.columns([3, 1])

with col1:
    user_query = st.text_input(
        "Enter your research topic:", 
        placeholder="e.g., What are the best practices for evaluating a RAG pipeline?",
        label_visibility="collapsed" # Hides the label to make the search bar look cleaner
    )

with col2:
    start_btn = st.button("🚀 Start Engine", type="primary", use_container_width=True)

# --- Execution Engine ---
if start_btn:
    if not user_query.strip():
        st.error("⚠️ Please enter a query to begin research.")
    else:
        st.divider()
        
        # Step-by-step progress UI
        with st.status("Initializing WebIntel Pipeline...", expanded=True) as status:
            
            st.write("🔍 Searching the web for authoritative sources...")
            target_urls = discover_sources(user_query)
            
            if not target_urls:
                status.update(label="Process Failed", state="error")
                st.error("No relevant websites found for this query. Try rephrasing.")
                st.stop()
                
            st.write(f"🕷️ Scraping and cleaning markdown from {len(target_urls)} sources...")
            extracted_data = extract_content(target_urls)
            
            st.write("🧠 Synthesizing information and generating report...")
            report = synthesize_report(user_query, extracted_data)
            
            st.write("📦 Packaging content into RAG-ready JSONL...")
            export_file = package_rag_data(user_query, extracted_data)
            
            status.update(label="✅ Research Completed Successfully!", state="complete", expanded=False)

        # --- Results Section ---
        st.markdown("### 📑 Results & Export")
        
        # Using Tabs to organize output cleanly
        tab1, tab2, tab3 = st.tabs(["📄 Executive Report", "🔗 Sources Used", "⚙️ RAG Export"])
        
        with tab1:
            # Wrap report in custom CSS box
            st.markdown('<div class="report-box">', unsafe_allow_html=True)
            st.markdown(report)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with tab2:
            st.markdown("The AI used the following raw sources to generate this report:")
            for data in extracted_data:
                # Use expanders so long text doesn't clutter the screen
                with st.expander(f"Source: {data['url']}"):
                    st.text(data['content'][:1000] + "...\n\n(Truncated for display)")
                    
        with tab3:
            st.success(f"Knowledge pack generated successfully: `{export_file}`")
            st.info("This JSONL file contains your chunked markdown, ready for vector database ingestion (ChromaDB, Pinecone, etc.).")
            
            with open(export_file, "r", encoding="utf-8") as f:
                file_data = f.read()
                
            st.download_button(
                label="⬇️ Download RAG Knowledge Pack (.jsonl)",
                data=file_data,
                file_name=export_file,
                mime="application/jsonlines",
                type="primary"
            )