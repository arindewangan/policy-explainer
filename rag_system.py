import os
import tempfile
import datetime
import google.generativeai as genai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
from config import Config
from database import SimpleDatabase, VectorStore

# Conditionally import streamlit to avoid warnings in terminal mode
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    st = None

class PolicyExplainerRAG:
    def __init__(self):
        self.embeddings = None
        self.db = SimpleDatabase()
        self.vectorstore = None
        self.llm = None
        
    def initialize_components(self):
        try:
            self.embeddings = self._initialize_embeddings()
            
            api_key = Config.GOOGLE_API_KEY
            # Only check Streamlit secrets if Streamlit is available
            if STREAMLIT_AVAILABLE and st and not api_key:
                try:
                    if "GOOGLE_API_KEY" in st.secrets:
                        api_key = st.secrets["GOOGLE_API_KEY"]
                except:
                    pass
            
            if api_key:
                genai.configure(api_key=api_key)
                self.llm = genai.GenerativeModel(Config.GEMINI_MODEL)
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.info(f"Using model: {Config.GEMINI_MODEL}")
                    except:
                        print(f"Using model: {Config.GEMINI_MODEL}")
                else:
                    print(f"Using model: {Config.GEMINI_MODEL}")
            else:
                error_msg = "Google API Key not found. Please set GOOGLE_API_KEY in .env file, environment variables, or Streamlit secrets."
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.error(error_msg)
                    except:
                        print(f"X {error_msg}")
                else:
                    print(f"X {error_msg}")
                return False
            
            self.vectorstore = VectorStore(self.embeddings, self.db)
            return True
            
        except Exception as e:
            error_msg = f"Error initializing components: {str(e)}"
            if STREAMLIT_AVAILABLE and st:
                try:
                    st.error(error_msg)
                except:
                    print(f"X {error_msg}")
            else:
                print(f"X {error_msg}")
            return False
    
    def _initialize_embeddings(self):
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=Config.EMBEDDING_MODEL,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True, 'batch_size': 16}
            )
            
            if embeddings.embed_query("test"):
                return embeddings
            else:
                raise Exception("Embedding test failed")
                
        except Exception:
            try:
                return HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)
            except Exception as e:
                raise Exception(f"All embedding configurations failed: {e}")
    
    def setup_database(self):
        try:
            if not self.vectorstore.initialize():
                return False
            
            doc_count = self.db.get_document_count()
            if doc_count > 0:
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.success(f"Database loaded: {doc_count} documents")
                    except:
                        print(f"✓ Database loaded: {doc_count} documents")
                else:
                    print(f"✓ Database loaded: {doc_count} documents")
            else:
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.info("New database created")
                    except:
                        print("New database created")
                else:
                    print("New database created")
            return True
            
        except Exception as e:
            error_msg = f"Database setup failed: {str(e)}"
            if STREAMLIT_AVAILABLE and st:
                try:
                    st.error(error_msg)
                except:
                    print(f"X {error_msg}")
            else:
                print(f"X {error_msg}")
            return False
    
    def clear_database(self):
        try:
            if self.vectorstore.reset():
                return True, "Database cleared successfully"
            return False, "Failed to clear database"
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def process_pdf(self, uploaded_file):
        tmp_file_path = None
        try:
            file_size = len(uploaded_file.getvalue())
            if file_size > Config.MAX_FILE_SIZE_MB * 1024 * 1024:
                error_msg = f"File too large. Please upload files smaller than {Config.MAX_FILE_SIZE_MB}MB."
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.error(error_msg)
                    except:
                        print(f"X {error_msg}")
                else:
                    print(f"X {error_msg}")
                return 0
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            try:
                loader = PyPDFLoader(tmp_file_path)
                documents = loader.load()
                if not documents:
                    error_msg = "No content found in PDF. Please check if the file is valid."
                    if STREAMLIT_AVAILABLE and st:
                        try:
                            st.error(error_msg)
                        except:
                            print(f"X {error_msg}")
                    else:
                        print(f"X {error_msg}")
                    return 0
            except Exception as e:
                error_msg = f"Failed to load PDF: {str(e)}"
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.error(error_msg)
                    except:
                        print(f"X {error_msg}")
                else:
                    print(f"X {error_msg}")
                return 0
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=Config.CHUNK_SIZE,
                chunk_overlap=Config.CHUNK_OVERLAP,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            
            chunks = text_splitter.split_documents(documents)
            if not chunks:
                error_msg = "No text chunks created from PDF. The document might be empty or corrupted."
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.error(error_msg)
                    except:
                        print(f"X {error_msg}")
                else:
                    print(f"X {error_msg}")
                return 0
            
            current_time = datetime.datetime.now().isoformat()
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "source": uploaded_file.name,
                    "chunk_id": i,
                    "total_chunks": len(chunks),
                    "upload_timestamp": current_time,
                    "file_size": file_size
                })
            
            if not self.vectorstore.vectorstore:
                error_msg = "Vector database not available. Please check database connection."
                if STREAMLIT_AVAILABLE and st:
                    try:
                        st.error(error_msg)
                    except:
                        print(f"X {error_msg}")
                else:
                    print(f"X {error_msg}")
                return 0
            
            self.vectorstore.add_documents(chunks)
            return len(chunks)
            
        except Exception as e:
            error_msg = f"Error processing PDF: {str(e)}"
            if STREAMLIT_AVAILABLE and st:
                try:
                    st.error(error_msg)
                except:
                    print(f"X {error_msg}")
            else:
                print(f"X {error_msg}")
            return 0
            
        finally:
            if tmp_file_path and os.path.exists(tmp_file_path):
                try:
                    os.unlink(tmp_file_path)
                except:
                    pass
    
    def retrieve_relevant_chunks(self, query, k=None):
        try:
            k = k or Config.DEFAULT_K
            docs = self.vectorstore.similarity_search_with_score(query, k=k)
            return [(doc, score) for doc, score in docs if score < Config.SIMILARITY_THRESHOLD]
        except Exception as e:
            error_msg = f"Error retrieving documents: {str(e)}"
            if STREAMLIT_AVAILABLE and st:
                try:
                    st.error(error_msg)
                except:
                    print(f"X {error_msg}")
            else:
                print(f"X {error_msg}")
            return []
    
    def generate_response(self, query, relevant_docs):
        try:
            context = "\n\n".join([doc.page_content for doc, _ in relevant_docs])
            
            prompt = f"""You are a helpful assistant that explains policy and regulation documents in simple, clear language.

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

Answer:"""
            
            response = self.llm.generate_content(prompt)
            return response.text
            
        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            if STREAMLIT_AVAILABLE and st:
                try:
                    st.error(error_msg)
                except:
                    print(f"X {error_msg}")
            else:
                print(f"X {error_msg}")
            return "Sorry, I encountered an error while generating the response."
    
    def get_database_stats(self):
        try:
            return {
                'total_documents': self.db.get_document_count(),
                'database_size_mb': self.db.get_database_size(),
                'database_connected': self.db.client is not None
            }
        except:
            return {'total_documents': 0, 'database_size_mb': 0, 'database_connected': False}