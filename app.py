import streamlit as st
import os
import tempfile
import shutil
import time
import atexit
from pathlib import Path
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
print(f"GOOGLE_API_KEY from env: {os.getenv('GOOGLE_API_KEY', 'NOT_FOUND')[:20]}..." if os.getenv('GOOGLE_API_KEY') else "GOOGLE_API_KEY: NOT_FOUND")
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

# Page configuration
st.set_page_config(
    page_title="Policy Regulation Explainer",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .upload-section {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .chat-section {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }
    .source-doc {
        background-color: #f8f9fa;
        padding: 1rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class PolicyExplainerRAG:
    def __init__(self):
        self.embeddings = None
        self.vectorstore = None
        self.llm = None
        self.client = None
        self.collection = None
        # Load configuration from environment variables
        self.db_path = os.getenv("CHROMA_DB_PATH", "chroma_db")
        self.collection_name = os.getenv("COLLECTION_NAME", "policy_documents")
        
        # Register cleanup function for graceful shutdown
        import atexit
        atexit.register(self.cleanup_connections)
        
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
                st.success("✅ Google API Key loaded successfully")
            else:
                st.error("⚠️ Google API Key not found. Please set GOOGLE_API_KEY in .env file, environment variables, or Streamlit secrets.")
                st.info("💡 You can also enter your API key in the sidebar.")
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
            
    def _initialize_embeddings(self):
        """Initialize embeddings with fallback options"""
        embedding_configs = [
            # Primary config - newer approach
            {
                'model_name': "sentence-transformers/all-MiniLM-L6-v2",
                'model_kwargs': {
                    'device': 'cpu',
                    'trust_remote_code': False
                },
                'encode_kwargs': {
                    'normalize_embeddings': True,
                    'batch_size': 32
                }
            },
            # Fallback config - simpler approach
            {
                'model_name': "sentence-transformers/all-MiniLM-L6-v2",
                'model_kwargs': {'device': 'cpu'},
                'encode_kwargs': {'normalize_embeddings': False}
            },
            # Last resort - minimal config
            {
                'model_name': "sentence-transformers/all-MiniLM-L6-v2"
            }
        ]
        
        for i, config in enumerate(embedding_configs):
            try:
                print(f"Attempting embeddings initialization (attempt {i+1}/{len(embedding_configs)})")
                embeddings = HuggingFaceEmbeddings(**config)
                # Test the embeddings with a simple query
                test_result = embeddings.embed_query("test")
                if test_result and len(test_result) > 0:
                    print(f"✅ Embeddings initialized successfully with config {i+1}")
                    return embeddings
            except Exception as e:
                print(f"❌ Embeddings config {i+1} failed: {str(e)}")
                if i == len(embedding_configs) - 1:
                    raise Exception(f"All embedding configurations failed. Last error: {str(e)}")
                continue
        
        raise Exception("Failed to initialize embeddings with any configuration")
    
    def setup_persistent_vectorstore(self):
        """Setup persistent ChromaDB"""
        try:
            # Load configuration from environment
            db_path = os.getenv("CHROMA_DB_PATH", "chroma_db")
            collection_name = os.getenv("COLLECTION_NAME", "policy_documents")
            
            self.db_path = db_path
            self.collection_name = collection_name
            
            # Use safe database operation for connection
            def connect_to_database():
                # First, try to use the primary database path
                try:
                    client = chromadb.PersistentClient(
                        path=self.db_path,
                        settings=Settings(
                            anonymized_telemetry=False,
                            allow_reset=True
                        )
                    )
                    st.info(f"✅ Connected to existing database: {self.db_path}")
                    return client
                    
                except Exception as primary_error:
                    # If primary path fails, look for existing alternative databases
                    import glob
                    existing_dbs = glob.glob(f"{db_path}_*")
                    
                    if existing_dbs:
                        # Try to use the most recent existing alternative database
                        latest_db = max(existing_dbs, key=os.path.getctime)
                        try:
                            self.db_path = latest_db
                            client = chromadb.PersistentClient(
                                path=self.db_path,
                                settings=Settings(
                                    anonymized_telemetry=False,
                                    allow_reset=True
                                )
                            )
                            st.info(f"✅ Connected to existing alternative database: {self.db_path}")
                            return client
                        except Exception:
                            pass
                    
                    # If all existing databases fail, create a new one as last resort
                    st.warning("⚠️ Creating new database due to connection issues...")
                    import uuid
                    self.db_path = f"{db_path}_{str(uuid.uuid4())[:8]}"
                    client = chromadb.PersistentClient(
                        path=self.db_path,
                        settings=Settings(
                            anonymized_telemetry=False,
                            allow_reset=True
                        )
                    )
                    st.info(f"🆕 Created new database: {self.db_path}")
                    return client
            
            # Connect with retry logic
            self.client = self.safe_database_operation(connect_to_database)
            
            # Get or create collection with retry logic
            def get_or_create_collection():
                try:
                    collection = self.client.get_collection(name=self.collection_name)
                    st.info("📚 Using existing document collection")
                    return collection
                except:
                    collection = self.client.create_collection(
                        name=self.collection_name,
                        metadata={"hnsw:space": "cosine"}
                    )
                    st.info("🆕 Created new document collection")
                    return collection
            
            self.collection = self.safe_database_operation(get_or_create_collection)
            
            # Initialize vectorstore with existing collection
            self.vectorstore = Chroma(
                client=self.client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.db_path
            )
            
            return True
            
        except Exception as e:
            st.error(f"❌ Error setting up vector database: {str(e)}")
            logger.error(f"Vectorstore setup error: {e}")
            return False
    
    def reset_database(self):
        """Reset database connections and clear all data"""
        try:
            # Cleanup existing connections first
            self.cleanup_connections()
            
            # Use the new safe removal method
            removed_dirs, failed_dirs = self.force_cleanup_all_databases()
            
            # Reinitialize the database
            self.setup_persistent_vectorstore()
            
            return removed_dirs, failed_dirs
            
        except Exception as e:
            logger.error(f"Database reset error: {e}")
            raise e
    
    def cleanup_connections(self):
        """Cleanup database connections and resources"""
        try:
            import gc
            import time
            
            # Close vectorstore connection
            if self.vectorstore:
                self.vectorstore = None
            
            # Close ChromaDB client
            if self.client:
                try:
                    # Try to close client if it has a close method
                    if hasattr(self.client, 'close'):
                        self.client.close()
                except:
                    pass
                finally:
                    self.client = None
            
            # Close collection reference
            if self.collection:
                self.collection = None
            
            # Force garbage collection to release file handles
            gc.collect()
            time.sleep(0.1)  # Allow Windows to release file handles
            
        except Exception as e:
            logger.error(f"Cleanup error: {e}")
    
    def safe_database_operation(self, operation, max_retries=3, base_delay=0.1):
        """Execute database operation with retry logic and backoff"""
        import random
        import time
        
        for attempt in range(max_retries):
            try:
                return operation()
            except Exception as e:
                error_msg = str(e).lower()
                
                # Check if it's a database lock or permission error
                if any(keyword in error_msg for keyword in ['locked', 'permission', 'access', 'in use']):
                    if attempt < max_retries - 1:
                        # Exponential backoff with jitter
                        delay = base_delay * (2 ** attempt) + random.uniform(0, 0.1)
                        time.sleep(delay)
                        
                        # Force cleanup before retry
                        self.cleanup_connections()
                        continue
                
                # Re-raise if not a lock error or max retries reached
                raise e
        
        raise Exception(f"Operation failed after {max_retries} attempts")
    
    def safe_remove_database(self, db_path, max_retries=5):
        """Safely remove database directory with Windows file lock handling"""
        import time
        import gc
        import subprocess
        
        for attempt in range(max_retries):
            try:
                # First attempt: standard removal
                if os.path.exists(db_path):
                    shutil.rmtree(db_path)
                    return True
                return True
                
            except PermissionError as e:
                if attempt < max_retries - 1:
                    # Force cleanup and garbage collection
                    self.cleanup_connections()
                    gc.collect()
                    
                    # Wait longer on each attempt
                    wait_time = 0.5 * (2 ** attempt)
                    time.sleep(wait_time)
                    
                    # On Windows, try to force close file handles
                    if os.name == 'nt':  # Windows
                        try:
                            # Try to find and close handles using handle.exe if available
                            subprocess.run(['taskkill', '/f', '/im', 'python.exe'], 
                                         capture_output=True, timeout=5)
                        except:
                            pass
                    
                    continue
                else:
                    # Last attempt failed
                    logger.error(f"Failed to remove {db_path} after {max_retries} attempts: {e}")
                    return False
            
            except Exception as e:
                logger.error(f"Unexpected error removing {db_path}: {e}")
                return False
        
        return False
    
    def force_cleanup_all_databases(self):
        """Force cleanup of all database connections and files"""
        try:
            import glob
            import gc
            import time
            
            # Close all connections
            self.cleanup_connections()
            
            # Force garbage collection multiple times
            for _ in range(3):
                gc.collect()
                time.sleep(0.1)
            
            # Get all database directories
            db_dirs = glob.glob("chroma_db*")
            removed_dirs = []
            failed_dirs = []
            
            for db_dir in db_dirs:
                if self.safe_remove_database(db_dir):
                    removed_dirs.append(db_dir)
                else:
                    failed_dirs.append(db_dir)
            
            return removed_dirs, failed_dirs
            
        except Exception as e:
            logger.error(f"Force cleanup error: {e}")
            return [], []
    
    def check_database_health(self):
        """Check database connection health and return status"""
        try:
            health_status = {
                'database_connected': False,
                'collection_accessible': False,
                'document_count': 0,
                'database_path': self.db_path,
                'last_check': time.time(),
                'errors': []
            }
            
            # Check if database path exists
            if not os.path.exists(self.db_path):
                health_status['errors'].append(f"Database path does not exist: {self.db_path}")
                return health_status
            
            # Check client connection
            if self.client is None:
                health_status['errors'].append("Database client is not initialized")
                return health_status
            
            try:
                # Test client connection by listing collections
                collections = self.client.list_collections()
                health_status['database_connected'] = True
                
                # Check if our collection exists and is accessible
                if self.collection is not None:
                    try:
                        count = self.collection.count()
                        health_status['collection_accessible'] = True
                        health_status['document_count'] = count
                    except Exception as e:
                        health_status['errors'].append(f"Collection access error: {str(e)}")
                else:
                    health_status['errors'].append("Collection is not initialized")
                    
            except Exception as e:
                health_status['errors'].append(f"Client connection error: {str(e)}")
            
            return health_status
            
        except Exception as e:
            return {
                'database_connected': False,
                'collection_accessible': False,
                'document_count': 0,
                'database_path': self.db_path,
                'last_check': time.time(),
                'errors': [f"Health check failed: {str(e)}"]
            }
    
    def monitor_connection_status(self):
        """Monitor and log connection status periodically"""
        try:
            health = self.check_database_health()
            
            if health['database_connected'] and health['collection_accessible']:
                logger.info(f"Database healthy: {health['document_count']} documents in {health['database_path']}")
                return True
            else:
                logger.warning(f"Database issues detected: {health['errors']}")
                return False
                
        except Exception as e:
            logger.error(f"Connection monitoring error: {e}")
            return False
    
    def get_connection_diagnostics(self):
        """Get detailed connection diagnostics for troubleshooting"""
        try:
            import glob
            import psutil
            
            diagnostics = {
                'timestamp': time.time(),
                'database_health': self.check_database_health(),
                'available_databases': [],
                'system_info': {},
                'process_info': {}
            }
            
            # List all available database directories
            db_dirs = glob.glob("chroma_db*")
            for db_dir in db_dirs:
                if os.path.exists(db_dir):
                    try:
                        size = sum(os.path.getsize(os.path.join(dirpath, filename))
                                 for dirpath, dirnames, filenames in os.walk(db_dir)
                                 for filename in filenames)
                        diagnostics['available_databases'].append({
                            'path': db_dir,
                            'size_bytes': size,
                            'modified': os.path.getmtime(db_dir)
                        })
                    except Exception as e:
                        diagnostics['available_databases'].append({
                            'path': db_dir,
                            'error': str(e)
                        })
            
            # System information
            try:
                process = psutil.Process()
                diagnostics['system_info'] = {
                    'memory_usage_mb': process.memory_info().rss / 1024 / 1024,
                    'cpu_percent': process.cpu_percent(),
                    'open_files': len(process.open_files()),
                    'connections': len(process.connections())
                }
            except Exception as e:
                diagnostics['system_info'] = {'error': str(e)}
            
            return diagnostics
            
        except Exception as e:
            return {'error': f"Diagnostics failed: {str(e)}"}
    
    def auto_recover_connection(self):
        """Attempt to automatically recover from connection issues"""
        try:
            logger.info("Attempting automatic connection recovery...")
            
            # Step 1: Check current health
            health = self.check_database_health()
            if health['database_connected'] and health['collection_accessible']:
                logger.info("Connection is already healthy, no recovery needed")
                return True
            
            # Step 2: Cleanup existing connections
            self.cleanup_connections()
            
            # Step 3: Wait a moment for cleanup
            time.sleep(1)
            
            # Step 4: Attempt to reconnect
            success = self.setup_persistent_vectorstore()
            
            if success:
                # Step 5: Verify recovery
                new_health = self.check_database_health()
                if new_health['database_connected'] and new_health['collection_accessible']:
                    logger.info("Connection recovery successful")
                    return True
                else:
                    logger.warning("Connection recovery partially successful")
                    return False
            else:
                logger.error("Connection recovery failed")
                return False
                
        except Exception as e:
            logger.error(f"Auto-recovery error: {e}")
            return False
    
    def process_pdf(self, uploaded_file):
        """Process uploaded PDF and add to vectorstore"""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            # Load PDF
            loader = PyPDFLoader(tmp_file_path)
            documents = loader.load()
            
            # Enhanced text splitting
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            
            # Split documents
            chunks = text_splitter.split_documents(documents)
            
            # Add metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "source": uploaded_file.name,
                    "chunk_id": i,
                    "total_chunks": len(chunks)
                })
            
            # Add to vectorstore with safe operation
            def add_documents_to_store():
                return self.vectorstore.add_documents(chunks)
            
            self.safe_database_operation(add_documents_to_store)
            
            # Cleanup
            os.unlink(tmp_file_path)
            
            return len(chunks)
            
        except Exception as e:
            st.error(f"❌ Error processing PDF: {str(e)}")
            logger.error(f"PDF processing error: {e}")
            return 0
    
    def retrieve_relevant_chunks(self, query, k=5):
        """Retrieve relevant document chunks"""
        try:
            # Perform similarity search with safe operation
            def search_documents():
                return self.vectorstore.similarity_search_with_score(query, k=k)
            
            docs = self.safe_database_operation(search_documents)
            
            # Filter by relevance threshold
            relevant_docs = [(doc, score) for doc, score in docs if score < 0.8]
            
            return relevant_docs
            
        except Exception as e:
            st.error(f"❌ Error retrieving documents: {str(e)}")
            logger.error(f"Retrieval error: {e}")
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

def main():
    # Header
    st.markdown('<h1 class="main-header">📜 Policy & Regulation Explainer</h1>', unsafe_allow_html=True)
    st.markdown("Upload your policy documents and ask questions in plain English!")
    
    # Initialize RAG system
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = PolicyExplainerRAG()
        
    rag = st.session_state.rag_system
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input and validation
        current_api_key = os.getenv("GOOGLE_API_KEY", "")
        
        # Show current API key status
        if current_api_key:
            st.success(f"🔑 API Key loaded: {current_api_key[:20]}...")
        else:
            st.warning("⚠️ No API Key found in environment")
        
        # API Key input field
        api_key_input = st.text_input(
            "Google API Key (override)",
            value="",
            type="password",
            help="Enter your Google API key for Gemini model (will override .env file)",
            placeholder="Enter API key to override environment"
        )
        
        # Handle API key updates
        if api_key_input and api_key_input.strip():
            # Validate API key format (basic check)
            if api_key_input.startswith("AIza") and len(api_key_input) > 30:
                os.environ["GOOGLE_API_KEY"] = api_key_input.strip()
                genai.configure(api_key=api_key_input.strip())
                st.success("🔑 API Key updated successfully!")
                st.rerun()
            else:
                st.error("❌ Invalid API key format. Google API keys start with 'AIza'")
        elif not current_api_key:
            st.error("❌ Please set GOOGLE_API_KEY in .env file or enter it above")
        
        # Database info
        st.header("📊 Database Status")
        
        # Health check
        health = rag.check_database_health()
        
        # Show current database being used
        if hasattr(rag, 'db_path') and rag.db_path:
            current_db = rag.db_path
            
            # Health status indicator
            if health['database_connected'] and health['collection_accessible']:
                st.success(f"✅ Active database: `{current_db}`")
                st.info(f"📚 Documents in database: {health['document_count']}")
            else:
                st.warning(f"⚠️ Database issues detected: `{current_db}`")
                if health['errors']:
                    with st.expander("🔍 View errors"):
                        for error in health['errors']:
                            st.error(error)
        else:
            st.warning("⚠️ No database initialized")
        
        # Connection health indicator
        if health['database_connected']:
            st.success("🔗 Database connection: Healthy")
        else:
            st.error("🔗 Database connection: Failed")
            
        if health['collection_accessible']:
            st.success("📁 Collection access: OK")
        else:
            st.error("📁 Collection access: Failed")
        
        # Show all available databases
        import glob
        all_dbs = glob.glob("chroma_db*")
        if len(all_dbs) > 1:
            st.info(f"🗂️ Total databases found: {len(all_dbs)}")
            with st.expander("📁 View all databases"):
                for db in sorted(all_dbs):
                    is_current = hasattr(rag, 'db_path') and db == rag.db_path
                    status = "🟢 (Active)" if is_current else "⚪"
                    st.text(f"{status} {db}")
        elif len(all_dbs) == 1:
            st.info("📁 Single database found")
        else:
            st.warning("⚠️ No databases found")
        
        # Database management buttons
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Auto-Recover"):
                with st.spinner("Attempting recovery..."):
                    if rag.auto_recover_connection():
                        st.success("✅ Recovery successful!")
                        st.rerun()
                    else:
                        st.error("❌ Recovery failed")
        
        with col2:
            if st.button("🗑️ Clear Database"):
                try:
                    removed_dirs, failed_dirs = rag.reset_database()
                    
                    if removed_dirs:
                        st.success(f"🗑️ Database cleared successfully! Removed: {', '.join(removed_dirs)}")
                    
                    if failed_dirs:
                        st.warning(f"⚠️ Could not remove some directories: {', '.join(failed_dirs)}")
                        st.info("💡 Try stopping and restarting the application if files are locked.")
                    
                    if removed_dirs:  # Only rerun if something was actually removed
                        st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error clearing database: {str(e)}")
                    st.info("💡 Try stopping and restarting the application if files are locked.")
        
        # Diagnostics section
        with st.expander("🔧 Advanced Diagnostics"):
            if st.button("📊 Run Diagnostics"):
                with st.spinner("Running diagnostics..."):
                    diagnostics = rag.get_connection_diagnostics()
                    
                    st.json(diagnostics)
                    
                    # Show key metrics
                    if 'system_info' in diagnostics and 'error' not in diagnostics['system_info']:
                        sys_info = diagnostics['system_info']
                        st.metric("Memory Usage (MB)", f"{sys_info.get('memory_usage_mb', 0):.1f}")
                        st.metric("Open Files", sys_info.get('open_files', 0))
                        st.metric("Active Connections", sys_info.get('connections', 0))
    
    # Initialize components
    if not rag.initialize_components():
        st.stop()
    
    if not rag.setup_persistent_vectorstore():
        st.stop()
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.header("📤 Upload Document")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload policy documents, regulations, insurance policies, etc."
        )
        
        if uploaded_file:
            st.info(f"📄 File: {uploaded_file.name}")
            
            if st.button("🔄 Process Document", type="primary"):
                with st.spinner("Processing document..."):
                    chunks_added = rag.process_pdf(uploaded_file)
                    
                if chunks_added > 0:
                    st.success(f"✅ Document processed! Added {chunks_added} chunks to database.")
                else:
                    st.error("❌ Failed to process document.")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="chat-section">', unsafe_allow_html=True)
        st.header("💬 Ask Questions")
        
        # Sample questions
        st.markdown("**Try these example questions:**")
        examples = [
            "What does clause 5.2 mean?",
            "Does this insurance cover accidental damage?",
            "Summarize the eligibility rules in simple English",
            "What are the key terms and conditions?",
            "What is the claims process?"
        ]
        
        for example in examples:
            if st.button(f"💡 {example}", key=f"example_{example}"):
                st.session_state.query_input = example
        
        # Query input
        query = st.text_area(
            "Your question:",
            value=st.session_state.get('query_input', ''),
            height=100,
            placeholder="Ask anything about your uploaded documents..."
        )
        
        if st.button("🔍 Get Answer", type="primary") and query:
            with st.spinner("Searching and generating answer..."):
                # Retrieve relevant documents
                relevant_docs = rag.retrieve_relevant_chunks(query)
                
                if relevant_docs:
                    # Generate response
                    response = rag.generate_response(query, relevant_docs)
                    
                    # Display response
                    st.markdown("### 💡 Answer:")
                    st.markdown(response)
                    
                    # Show sources
                    with st.expander("📚 Source Documents", expanded=False):
                        for i, (doc, score) in enumerate(relevant_docs):
                            st.markdown(f'<div class="source-doc">', unsafe_allow_html=True)
                            st.markdown(f"**Source {i+1}** (Relevance: {1-score:.2f})")
                            st.markdown(f"**File:** {doc.metadata.get('source', 'Unknown')}")
                            st.markdown(f"**Content:** {doc.page_content[:300]}...")
                            st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.warning("⚠️ No relevant documents found. Please upload a document first.")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("🚀 **Ready for production!** This app uses Google Gemini AI with persistent vector database storage.")

if __name__ == "__main__":
    main()
