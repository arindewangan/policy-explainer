import streamlit as st
import os
import tempfile
import shutil
import time
import atexit
import gc
import glob
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
# Try multiple approaches to ensure .env is loaded
env_file = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_file)  # Load from specific path
load_dotenv()  # Also try default loading

# Debug: Check if .env file is loaded
print(f"Current working directory: {os.getcwd()}")
print(f".env file path: {env_file}")
print(f".env file exists: {env_file.exists()}")

# API key loaded (hidden for security)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
import chromadb
from chromadb.config import Settings
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleDatabase:
    """Simple database operations: load, append, clear"""
    
    def __init__(self, db_path: str = "chroma_db", collection_name: str = "policy_documents"):
        self.db_path = db_path
        self.collection_name = collection_name
        self.client = None
        self.collection = None
    
    def connect(self):
        """Connect to database, create if doesn't exist"""
        try:
            self.client = chromadb.PersistentClient(
                path=self.db_path,
                settings=Settings(anonymized_telemetry=False, allow_reset=True)
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
            except:
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
            
            return True
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            return False
    
    def get_document_count(self):
        """Get number of documents in database"""
        try:
            if self.collection:
                return self.collection.count()
            return 0
        except:
            return 0
    
    def clear_all(self):
        """Clear all documents from database"""
        try:
            if self.client and self.collection:
                # Delete and recreate collection
                self.client.delete_collection(name=self.collection_name)
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                return True
        except Exception as e:
            logger.error(f"Clear database failed: {e}")
        return False

# Page configuration
st.set_page_config(
    page_title="Policy Regulation Explainer",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI - optimized
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-doc {
        background-color: #f8f9fa;
        padding: 1rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    /* Hide Streamlit default elements for cleaner UI */
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    .stDecoration {display:none;}
</style>
""", unsafe_allow_html=True)

class PolicyExplainerRAG:
    def __init__(self):
        self.embeddings = None
        self.vectorstore = None
        self.llm = None
        
        # Simple database setup
        self.db_path = os.getenv("CHROMA_DB_PATH", "chroma_db")
        self.collection_name = os.getenv("COLLECTION_NAME", "policy_documents")
        self.db = SimpleDatabase(self.db_path, self.collection_name)
        
    def initialize_components(self):
        """Initialize embeddings and Gemini model"""
        try:
            # Initialize embeddings with improved error handling
            self.embeddings = self._initialize_embeddings()
            
            # Initialize Gemini - check environment variables first, then secrets
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key and "GOOGLE_API_KEY" in st.secrets:
                api_key = st.secrets["GOOGLE_API_KEY"]
            
            if api_key:
                genai.configure(api_key=api_key)
                # API key configured (hidden for security)
            else:
                st.error("⚠️ Google API Key not found. Please set GOOGLE_API_KEY in .env file, environment variables, or Streamlit secrets.")
                return False
                
            # Get model name from environment variable
            model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            self.llm = genai.GenerativeModel(model_name)
            st.info(f"🤖 Using model: {model_name}")
            
            return True
            
        except Exception as e:
            error_msg = f"Error initializing components: {str(e)}"
            print(f"ERROR:__main__:{error_msg}")
            st.error(f"❌ {error_msg}")
            return False
            
    @st.cache_resource
    def _initialize_embeddings(_self):
        """Initialize embeddings with caching and optimized config"""
        try:
            # Use optimized config for better performance
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True, 'batch_size': 16}
            )
            
            # Quick test
            test_result = embeddings.embed_query("test")
            if test_result and len(test_result) > 0:
                logger.info("✅ Embeddings initialized successfully")
                return embeddings
            else:
                raise Exception("Embedding test failed")
                
        except Exception as e:
            logger.error(f"Embeddings initialization failed: {e}")
            # Fallback to minimal config
            try:
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                logger.info("✅ Embeddings initialized with fallback config")
                return embeddings
            except Exception as fallback_error:
                raise Exception(f"All embedding configurations failed: {fallback_error}")
    
    def setup_database(self):
        """Setup database - load existing or create new"""
        try:
            if not self.db.connect():
                return False
            
            # Initialize vectorstore
            self.vectorstore = Chroma(
                client=self.db.client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.db_path
            )
            
            doc_count = self.db.get_document_count()
            if doc_count > 0:
                st.success(f"✅ Database loaded: {doc_count} documents")
            else:
                st.info("📁 New database created")
            
            return True
            
        except Exception as e:
            st.error(f"❌ Database setup failed: {str(e)}")
            return False
    
    def clear_database(self):
        """Clear all documents from database"""
        try:
            if self.db.clear_all():
                # Reinitialize vectorstore
                self.vectorstore = Chroma(
                    client=self.db.client,
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings,
                    persist_directory=self.db_path
                )
                return True, "Database cleared successfully"
            return False, "Failed to clear database"
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def process_pdf(self, uploaded_file):
        """Process uploaded PDF and add to vectorstore"""
        tmp_file_path = None
        try:
            # Validate file size (limit to 50MB)
            file_size = len(uploaded_file.getvalue())
            if file_size > 50 * 1024 * 1024:  # 50MB limit
                st.error("❌ File too large. Please upload files smaller than 50MB.")
                return 0
            
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            # Load PDF with error handling
            try:
                loader = PyPDFLoader(tmp_file_path)
                documents = loader.load()
                
                if not documents:
                    st.error("❌ No content found in PDF. Please check if the file is valid.")
                    return 0
                    
            except Exception as e:
                st.error(f"❌ Failed to load PDF: {str(e)}")
                logger.error(f"PDF loading error: {e}")
                return 0
            
            # Enhanced text splitting with configuration from environment
            chunk_size = int(os.getenv("CHUNK_SIZE", 1000))
            chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 200))
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            
            # Split documents
            chunks = text_splitter.split_documents(documents)
            
            if not chunks:
                st.error("❌ No text chunks created from PDF. The document might be empty or corrupted.")
                return 0
            
            # Add metadata with timestamp
            import datetime
            current_time = datetime.datetime.now().isoformat()
            
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "source": uploaded_file.name,
                    "chunk_id": i,
                    "total_chunks": len(chunks),
                    "upload_timestamp": current_time,
                    "file_size": file_size
                })
            
            # Check if vectorstore is available
            if not self.vectorstore:
                st.error("❌ Vector database not available. Please check database connection.")
                return 0
            
            # Add to vectorstore
            self.vectorstore.add_documents(chunks)
            
            logger.info(f"Successfully processed {uploaded_file.name}: {len(chunks)} chunks added")
            return len(chunks)
            
        except Exception as e:
            error_msg = f"Error processing PDF: {str(e)}"
            st.error(f"❌ {error_msg}")
            logger.error(f"PDF processing error: {e}")
            return 0
            
        finally:
            # Cleanup temporary file
            if tmp_file_path and os.path.exists(tmp_file_path):
                try:
                    os.unlink(tmp_file_path)
                except Exception as e:
                    logger.warning(f"Failed to cleanup temporary file {tmp_file_path}: {e}")
    
    def retrieve_relevant_chunks(self, query, k=5):
        """Retrieve relevant document chunks"""
        try:
            docs = self.vectorstore.similarity_search_with_score(query, k=k)
            # Filter by relevance threshold
            relevant_docs = [(doc, score) for doc, score in docs if score < 0.8]
            return relevant_docs
        except Exception as e:
            st.error(f"❌ Error retrieving documents: {str(e)}")
            return []
    
    def generate_response(self, query, relevant_docs):
        """Generate response using Gemini with retrieved context"""
        try:
            # Prepare context
            context = "\n\n".join([doc.page_content for doc, _ in relevant_docs])
            
            # Create prompt
            prompt = f"""
You are a helpful assistant that explains policy and regulation documents in simple, clear language.

Context from the document:
{context}

User Question: {query}

Instructions:
1. Answer the question based ONLY on the provided context
2. Explain complex terms in simple language
3. If the context doesn't contain enough information, say so clearly
4. Use bullet points or numbered lists when appropriate
5. Be concise but thorough
6. If referring to specific clauses or sections, mention them clearly

Answer:
"""
            
            # Generate response
            response = self.llm.generate_content(prompt)
            return response.text
            
        except Exception as e:
            st.error(f"❌ Error generating response: {str(e)}")
            logger.error(f"Response generation error: {e}")
            return "Sorry, I encountered an error while generating the response."
    

    
    def get_database_stats(self):
        """Get simple database statistics"""
        try:
            doc_count = self.db.get_document_count()
            
            # Calculate database size
            size_mb = 0
            if os.path.exists(self.db_path):
                try:
                    size = sum(os.path.getsize(os.path.join(dirpath, filename))
                             for dirpath, dirnames, filenames in os.walk(self.db_path)
                             for filename in filenames)
                    size_mb = round(size / (1024 * 1024), 2)
                except:
                    size_mb = 0
            
            return {
                'total_documents': doc_count,
                'database_size_mb': size_mb,
                'database_connected': self.db.client is not None
            }
        except:
            return {
                'total_documents': 0,
                'database_size_mb': 0,
                'database_connected': False
            }

@st.cache_resource
def get_rag_system():
    """Initialize RAG system with caching for better performance"""
    return PolicyExplainerRAG()

def main():
    # Header
    st.markdown('<h1 class="main-header">📜 Policy & Regulation Explainer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Upload your policy documents and ask questions in plain English!</p>', unsafe_allow_html=True)
    
    # Initialize RAG system with caching
    rag = get_rag_system()
    
    # Simple sidebar
    with st.sidebar:
        st.header("⚙️ Database")
        
        # Get simple stats
        stats = rag.get_database_stats()
        
        # Status display
        if stats['database_connected']:
            st.success(f"✅ {stats['total_documents']} docs • {stats['database_size_mb']:.1f}MB")
        else:
            st.error("❌ Database not connected")
        
        # Clear database functionality
        if stats['total_documents'] > 0:
            st.divider()
            if 'confirm_clear' not in st.session_state:
                st.session_state.confirm_clear = False
            
            if not st.session_state.confirm_clear:
                if st.button("🗑️ Clear All Data", use_container_width=True):
                    st.session_state.confirm_clear = True
                    st.rerun()
            else:
                st.error("⚠️ Delete all documents?")
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button("✅ Yes"):
                        success, message = rag.clear_database()
                        if success:
                            st.success("✅ Cleared!")
                        else:
                            st.error(f"❌ {message}")
                        st.session_state.confirm_clear = False
                        st.rerun()
                
                with col2:
                    if st.button("❌ No"):
                        st.session_state.confirm_clear = False
                        st.rerun()
    
    # Simple initialization
    if 'initialized' not in st.session_state:
        with st.spinner("🔄 Initializing..."):
            components_ok = rag.initialize_components()
            db_ok = rag.setup_database()
            st.session_state.initialized = components_ok and db_ok
            
        if not st.session_state.initialized:
            st.error("❌ Initialization failed. Check your API key and try refreshing.")
            return
    
    # Main content area - removed white boxes
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Document")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload policy documents, regulations, insurance policies, etc."
        )
        
        if uploaded_file:
            st.info(f"📄 {uploaded_file.name} ({uploaded_file.size // 1024}KB)")
            
            if st.button("🔄 Process Document", type="primary", use_container_width=True):
                with st.spinner("Processing document..."):
                    chunks_added = rag.process_pdf(uploaded_file)
                    
                if chunks_added > 0:
                    st.success(f"✅ Added {chunks_added} chunks to database")
                    st.rerun()  # Refresh to update sidebar stats
                else:
                    st.error("❌ Failed to process document")
    
    with col2:
        st.header("💬 Ask Questions")
        
        # Compact example questions
        with st.expander("💡 Example Questions"):
            examples = [
                "What does clause 5.2 mean?",
                "Does this insurance cover accidental damage?", 
                "Summarize the eligibility rules",
                "What are the key terms?",
                "What is the claims process?"
            ]
            
            for example in examples:
                if st.button(example, key=f"ex_{hash(example)}", use_container_width=True):
                    st.session_state.query_input = example
                    st.rerun()
        
        # Query input
        query = st.text_area(
            "Your question:",
            value=st.session_state.get('query_input', ''),
            height=100,
            placeholder="Ask anything about your uploaded documents...",
            key="main_query"
        )
        
        if st.button("🔍 Get Answer", type="primary", use_container_width=True) and query:
            with st.spinner("Generating answer..."):
                relevant_docs = rag.retrieve_relevant_chunks(query)
                
                if relevant_docs:
                    response = rag.generate_response(query, relevant_docs)
                    
                    st.markdown("### 💡 Answer:")
                    st.markdown(response)
                    
                    # Compact source display
                    with st.expander(f"📚 Sources ({len(relevant_docs)} found)"):
                        for i, (doc, score) in enumerate(relevant_docs):
                            st.markdown(f'<div class="source-doc">', unsafe_allow_html=True)
                            st.markdown(f"**{i+1}.** {doc.metadata.get('source', 'Unknown')} (Score: {1-score:.2f})")
                            st.markdown(f"{doc.page_content[:200]}...")
                            st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.warning("⚠️ No relevant documents found. Upload a document first.")
    
    # Footer
    st.markdown("---")
    st.markdown("Designed & Developed By: **Arin Dewangan**")

if __name__ == "__main__":
    main()
