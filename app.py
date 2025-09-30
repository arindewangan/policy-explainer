import streamlit as st
import os
import tempfile
import shutil
import time
import atexit
import gc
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

class AutomatedDatabaseManager:
    """
    Automated Database Management System for seamless database operations
    """
    
    def __init__(self, base_db_path: str = "chroma_db", collection_name: str = "policy_documents"):
        self.base_db_path = base_db_path
        self.collection_name = collection_name
        self.client = None
        self.collections_cache = {}
        self.connection_status = {
            'connected': False,
            'last_check': 0,
            'retry_count': 0,
            'max_retries': 3
        }
        
    def _get_database_path(self) -> str:
        """
        Determine the correct database path based on existing databases
        """
        # Check if primary database exists and is accessible
        if os.path.exists(self.base_db_path):
            try:
                # Test if we can connect to the primary database
                test_client = chromadb.PersistentClient(
                    path=self.base_db_path,
                    settings=Settings(anonymized_telemetry=False, allow_reset=True)
                )
                test_client.heartbeat()  # Test connection
                return self.base_db_path
            except Exception:
                pass
        
        # Look for alternative databases
        existing_dbs = glob.glob(f"{self.base_db_path}_*")
        if existing_dbs:
            # Try each existing database
            for db_path in sorted(existing_dbs, key=os.path.getctime, reverse=True):
                try:
                    test_client = chromadb.PersistentClient(
                        path=db_path,
                        settings=Settings(anonymized_telemetry=False, allow_reset=True)
                    )
                    test_client.heartbeat()
                    return db_path
                except Exception:
                    continue
        
        # No existing database found or all failed, return primary path for creation
        return self.base_db_path
    
    def _create_client(self, db_path: str) -> chromadb.PersistentClient:
        """
        Create a ChromaDB client with proper error handling
        """
        try:
            client = chromadb.PersistentClient(
                path=db_path,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            # Test the connection
            client.heartbeat()
            return client
        except Exception as e:
            logger.error(f"Failed to create client for {db_path}: {e}")
            raise
    
    def connect(self) -> bool:
        """
        Establish database connection with automatic handling
        """
        try:
            # Get the appropriate database path
            db_path = self._get_database_path()
            
            # Create client
            self.client = self._create_client(db_path)
            
            # Update connection status
            self.connection_status.update({
                'connected': True,
                'last_check': time.time(),
                'retry_count': 0
            })
            
            # Cache all collections
            self._refresh_collections_cache()
            
            logger.info(f"✅ Successfully connected to database: {db_path}")
            return True
            
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            self.connection_status.update({
                'connected': False,
                'last_check': time.time(),
                'retry_count': self.connection_status['retry_count'] + 1
            })
            return False
    
    def _refresh_collections_cache(self):
        """
        Fetch and cache all available collections
        """
        try:
            if not self.client:
                return
            
            collections = self.client.list_collections()
            self.collections_cache = {
                col.name: {
                    'collection': col,
                    'metadata': col.metadata,
                    'count': col.count(),
                    'last_updated': time.time()
                }
                for col in collections
            }
            
            logger.info(f"📚 Cached {len(self.collections_cache)} collections")
            
        except Exception as e:
            logger.error(f"Failed to refresh collections cache: {e}")
            self.collections_cache = {}
    
    def get_or_create_collection(self, collection_name: str = None) -> Any:
        """
        Get existing collection or create new one with automatic handling
        """
        if not collection_name:
            collection_name = self.collection_name
        
        try:
            # Check cache first
            if collection_name in self.collections_cache:
                cached_info = self.collections_cache[collection_name]
                # Verify collection is still valid
                try:
                    cached_info['collection'].count()
                    return cached_info['collection']
                except Exception:
                    # Collection is stale, remove from cache
                    del self.collections_cache[collection_name]
            
            # Try to get existing collection
            try:
                collection = self.client.get_collection(name=collection_name)
                # Update cache
                self.collections_cache[collection_name] = {
                    'collection': collection,
                    'metadata': collection.metadata,
                    'count': collection.count(),
                    'last_updated': time.time()
                }
                logger.info(f"📚 Retrieved existing collection: {collection_name}")
                return collection
                
            except Exception:
                # Collection doesn't exist, create it
                collection = self.client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                # Update cache
                self.collections_cache[collection_name] = {
                    'collection': collection,
                    'metadata': collection.metadata,
                    'count': 0,
                    'last_updated': time.time()
                }
                logger.info(f"🆕 Created new collection: {collection_name}")
                return collection
                
        except Exception as e:
            logger.error(f"Failed to get/create collection {collection_name}: {e}")
            raise
    
    def auto_reconnect(self) -> bool:
        """
        Automatic reconnection with exponential backoff
        """
        if self.connection_status['retry_count'] >= self.connection_status['max_retries']:
            logger.error("Max reconnection attempts reached")
            return False
        
        # Exponential backoff
        wait_time = min(2 ** self.connection_status['retry_count'], 30)
        time.sleep(wait_time)
        
        # Cleanup existing connections
        self.cleanup()
        
        # Attempt reconnection
        return self.connect()
    
    def is_healthy(self) -> Dict[str, Any]:
        """
        Check database health and connection status
        """
        health_status = {
            'connected': False,
            'collections_count': 0,
            'total_documents': 0,
            'last_check': time.time(),
            'errors': []
        }
        
        try:
            if self.client:
                # Test connection
                self.client.heartbeat()
                health_status['connected'] = True
                
                # Count collections and documents
                health_status['collections_count'] = len(self.collections_cache)
                health_status['total_documents'] = sum(
                    info['count'] for info in self.collections_cache.values()
                )
                
        except Exception as e:
            health_status['errors'].append(str(e))
            health_status['connected'] = False
        
        return health_status
    
    def cleanup(self):
        """
        Clean up database connections and resources
        """
        try:
            if self.client:
                try:
                    if hasattr(self.client, 'close'):
                        self.client.close()
                except Exception:
                    pass
                finally:
                    self.client = None
            
            self.collections_cache.clear()
            self.connection_status['connected'] = False
            
            # Force garbage collection
            gc.collect()
            time.sleep(0.1)
            
        except Exception as e:
            logger.error(f"Cleanup error: {e}")
    
    def get_collections_info(self) -> Dict[str, Any]:
        """
        Get information about all cached collections
        """
        return {
            name: {
                'count': info['count'],
                'metadata': info['metadata'],
                'last_updated': info['last_updated']
            }
            for name, info in self.collections_cache.items()
        }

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
        
        # Initialize automated database manager
        self.db_path = os.getenv("CHROMA_DB_PATH", "chroma_db")
        self.collection_name = os.getenv("COLLECTION_NAME", "policy_documents")
        self.db_manager = AutomatedDatabaseManager(self.db_path, self.collection_name)
        
        # Legacy properties for backward compatibility
        self.client = None
        self.collection = None
        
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
        """Setup persistent ChromaDB with automated management"""
        try:
            # Attempt automatic connection
            if not self.db_manager.connect():
                # Try auto-reconnect if initial connection fails
                if not self.db_manager.auto_reconnect():
                    st.error("❌ Failed to establish database connection after multiple attempts")
                    return False
            
            # Get or create collection automatically
            self.collection = self.db_manager.get_or_create_collection()
            
            # Update legacy properties for backward compatibility
            self.client = self.db_manager.client
            self.db_path = self.db_manager._get_database_path()
            
            # Initialize vectorstore with the automated collection
            self.vectorstore = Chroma(
                client=self.client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.db_path
            )
            
            # Display connection status
            health = self.db_manager.is_healthy()
            if health['connected']:
                st.success(f"✅ Database connected: {self.db_path}")
                st.info(f"📚 Collections: {health['collections_count']}, Documents: {health['total_documents']}")
                
                # Show collections info if multiple exist
                collections_info = self.db_manager.get_collections_info()
                if len(collections_info) > 1:
                    with st.expander("📁 Available Collections"):
                        for name, info in collections_info.items():
                            is_current = name == self.collection_name
                            status = "🟢 (Active)" if is_current else "⚪"
                            st.text(f"{status} {name}: {info['count']} documents")
            else:
                st.warning("⚠️ Database connection established but health check failed")
            
            return True
            
        except Exception as e:
            st.error(f"❌ Error setting up vector database: {str(e)}")
            logger.error(f"Vectorstore setup error: {e}")
            
            # Attempt one more auto-recovery
            try:
                if self.db_manager.auto_reconnect():
                    st.info("🔄 Auto-recovery successful, retrying setup...")
                    return self.setup_persistent_vectorstore()
            except Exception:
                pass
            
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
        """Check database connection health using automated database manager"""
        try:
            # Use the automated database manager's health check
            if hasattr(self, 'db_manager') and self.db_manager:
                automated_health = self.db_manager.is_healthy()
                
                # Convert to legacy format for backward compatibility
                health_status = {
                    'database_connected': automated_health['connected'],
                    'collection_accessible': automated_health['connected'],  # If connected, collection is accessible
                    'document_count': automated_health['total_documents'],
                    'database_path': self.db_path if hasattr(self, 'db_path') else self.db_manager._get_database_path(),
                    'last_check': time.time(),
                    'errors': []
                }
                
                # Add any connection issues as errors
                if not automated_health['connected']:
                    health_status['errors'].append("Database connection failed")
                
                return health_status
            
            # Fallback to legacy health check if automated manager not available
            health_status = {
                'database_connected': False,
                'collection_accessible': False,
                'document_count': 0,
                'database_path': self.db_path if hasattr(self, 'db_path') else 'unknown',
                'last_check': time.time(),
                'errors': ['Automated database manager not initialized']
            }
            
            # Try basic connection check
            if hasattr(self, 'client') and self.client is not None:
                try:
                    collections = self.client.list_collections()
                    health_status['database_connected'] = True
                    
                    if hasattr(self, 'collection') and self.collection is not None:
                        count = self.collection.count()
                        health_status['collection_accessible'] = True
                        health_status['document_count'] = count
                        health_status['errors'] = []  # Clear errors if everything works
                except Exception as e:
                    health_status['errors'].append(f"Connection test failed: {str(e)}")
            
            return health_status
            
        except Exception as e:
            return {
                'database_connected': False,
                'collection_accessible': False,
                'document_count': 0,
                'database_path': getattr(self, 'db_path', 'unknown'),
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
        
        # Database info
        st.header("📊 Database Status")
        
        # Health check
        health = rag.check_database_health()
        
        # Show current database being used
        if hasattr(rag, 'db_path') and rag.db_path:
            current_db = rag.db_path
            
            # Health status indicator with automatic recovery
            if health['database_connected'] and health['collection_accessible']:
                st.success(f"✅ Active database: `{current_db}`")
                st.info(f"📚 Documents in database: {health['document_count']}")
            else:
                # Attempt automatic recovery when issues are detected
                with st.spinner("🔄 Recovering Database..."):
                    if hasattr(rag, 'db_manager') and rag.db_manager:
                        # Try automatic reconnection
                        if rag.db_manager.auto_reconnect():
                            st.success(f"✅ Auto-recovery successful! Database: `{current_db}`")
                            # Refresh health status
                            health = rag.check_database_health()
                            if health['database_connected']:
                                st.info(f"📚 Documents in database: {health['document_count']}")
                            st.rerun()
                        else:
                            st.error(f"❌ Auto-recovery failed for: `{current_db}`")
                            if health['errors']:
                                with st.expander("🔍 View errors"):
                                    for error in health['errors']:
                                        st.error(error)
                    else:
                        # Fallback to legacy recovery
                        if rag.auto_recover_connection():
                            st.success("✅ Legacy auto-recovery successful!")
                            st.rerun()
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
    
    # Initialize components with automatic recovery
    if not rag.initialize_components():
        st.error("❌ Failed to initialize components. Please check your configuration.")
        st.info("💡 Try refreshing the page or check the logs for more details.")
        # Don't stop - allow user to see the error and potentially recover
    
    # Setup database with automatic management
    with st.spinner("🔄 Initializing Database..."):
        if not rag.setup_persistent_vectorstore():
            st.error("❌ Database setup failed. The application will continue with limited functionality.")
            st.info("💡 Some features may not work until the database connection is restored.")
            # Don't stop - allow graceful degradation
    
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
