import streamlit as st
from rag_system import PolicyExplainerRAG

st.set_page_config(page_title="Policy Regulation Explainer", page_icon="📋", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main-header {font-size: 2.5rem; color: #1f77b4; text-align: center; margin-bottom: 1rem;}
    .subtitle {text-align: center; font-size: 1.2rem; color: #666; margin-bottom: 2rem;}
    .source-doc {background-color: #f8f9fa; padding: 1rem; border-left: 4px solid #1f77b4; margin: 0.5rem 0; border-radius: 5px;}
    .stDeployButton {display:none;} footer {visibility: hidden;} .stDecoration {display:none;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_rag_system():
    return PolicyExplainerRAG()

st.markdown('<h1 class="main-header">Policy & Regulation Explainer</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload your policy documents and ask questions in plain English!</p>', unsafe_allow_html=True)

rag = get_rag_system()

# Initialize first
if 'initialized' not in st.session_state:
    with st.spinner("Initializing..."):
        components_ok = rag.initialize_components()
        db_ok = rag.setup_database()
        st.session_state.initialized = components_ok and db_ok
        
    if not st.session_state.initialized:
        st.error("Initialization failed. Check your API key and try refreshing.")
        st.stop()

# Sidebar (after initialization)
with st.sidebar:
    st.header("Database")
    stats = rag.get_database_stats()
    
    if stats['database_connected']:
        st.success(f"✓ {stats['total_documents']} docs • {stats['database_size_mb']:.1f}MB")
    else:
        st.error("X Database not connected")
    
    if stats['total_documents'] > 0:
        st.divider()
        if 'confirm_clear' not in st.session_state:
            st.session_state.confirm_clear = False
        
        if not st.session_state.confirm_clear:
            if st.button("Clear All Data", use_container_width=True):
                st.session_state.confirm_clear = True
                st.rerun()
        else:
            st.error("! Delete all documents?")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("✓ Yes"):
                    success, message = rag.clear_database()
                    if success:
                        st.success("✓ Cleared!")
                    else:
                        st.error(f"X {message}")
                    st.session_state.confirm_clear = False
                    st.rerun()
            
            with col2:
                if st.button("X No"):
                    st.session_state.confirm_clear = False
                    st.rerun()

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("Upload Document")
    
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf", help="Upload policy documents, regulations, insurance policies, etc.")
    
    if uploaded_file:
        st.info(f"{uploaded_file.name} ({uploaded_file.size // 1024}KB)")
        
        if st.button("Process Document", type="primary", use_container_width=True):
            with st.spinner("Processing document..."):
                chunks_added = rag.process_pdf(uploaded_file)
                
            if chunks_added > 0:
                st.success(f"✓ Added {chunks_added} chunks to database")
                st.rerun()
            else:
                st.error("X Failed to process document")

with col2:
    st.header("Ask Questions")
    
    with st.expander("Example Questions"):
        examples = ["What does clause 5.2 mean?", "Does this insurance cover accidental damage?", "Summarize the eligibility rules", "What are the key terms?", "What is the claims process?"]
        
        for example in examples:
            if st.button(example, key=f"ex_{hash(example)}", use_container_width=True):
                st.session_state.query_input = example
                st.rerun()
    
    query = st.text_area("Your question:", value=st.session_state.get('query_input', ''), height=100, placeholder="Ask anything about your uploaded documents...", key="main_query")
    
    if st.button("Get Answer", type="primary", use_container_width=True) and query:
        with st.spinner("Generating answer..."):
            relevant_docs = rag.retrieve_relevant_chunks(query)
            
            if relevant_docs:
                response = rag.generate_response(query, relevant_docs)
                
                st.markdown("### Answer:")
                st.markdown(response)
                
                with st.expander(f"Sources ({len(relevant_docs)} found)"):
                    for i, (doc, score) in enumerate(relevant_docs):
                        st.markdown(f'<div class="source-doc">', unsafe_allow_html=True)
                        st.markdown(f"**{i+1}.** {doc.metadata.get('source', 'Unknown')} (Score: {1-score:.2f})")
                        st.markdown(f"{doc.page_content[:200]}...")
                        st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.warning("! No relevant documents found. Upload a document first.")

st.markdown("---")
st.markdown("Designed & Developed By: **Arin Dewangan**")