# 📜 Policy & Regulation Explainer Chatbot

This application solves the common problem of understanding complex legal and policy documents by providing an intelligent chatbot interface. Users can upload PDF documents and ask questions in natural language to receive clear, contextual explanations with source citations. The system uses advanced RAG (Retrieval-Augmented Generation) techniques to retrieve relevant document sections and generate accurate, easy-to-understand responses.

**Key Capabilities:**
- Upload and process PDF policy documents, regulations, and legal texts
- Ask questions in natural language and receive clear explanations
- View source citations showing exactly which document sections were used
- Persistent local ChromaDB vector database for storing processed documents
- Both web interface and command-line interface support
- Performance testing and benchmarking capabilities
- Automated database health monitoring and recovery
- Modern, responsive web interface with Streamlit

## 🏗️ System Architecture

### RAG (Retrieval-Augmented Generation) Pipeline

This application implements a sophisticated RAG architecture that combines document retrieval with generative AI to provide accurate, contextual responses:

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   PDF Upload    │───▶│  Document        │───▶│   Text          │
│   & Validation  │    │  Processing      │    │   Chunking      │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   User Query    │    │   PyPDFLoader    │    │ RecursiveChar   │
│   Processing    │    │   (LangChain)    │    │ TextSplitter    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
        │                                               │
        ▼                                               ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Semantic      │◀───│   ChromaDB       │◀───│   Embedding     │
│   Search        │    │   Vector Store   │    │   Generation    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
        │                                               │
        ▼                                               ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Context       │    │   HuggingFace    │    │   Sentence      │
│   Retrieval     │    │   Embeddings     │    │   Transformers  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
        │
        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Response      │───▶│   Google Gemini  │───▶│   Final Answer  │
│   Generation    │    │   AI Model       │    │   with Sources  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```


## 📁 Project Structure & File Organization

```
policy-regulation-explainer-chatbot/
├── 📄 main.py                   # Terminal interface & CLI commands
├── 🌐 web.py                    # Streamlit web application
├── ⚙️ config.py                 # Configuration management & environment settings
├── 🗄️ database.py               # ChromaDB database operations & vector store
├── 🤖 rag_system.py             # Complete RAG pipeline implementation
├── 📊 test_performance.py       # Performance testing, analysis & benchmarking
├── 📋 requirements.txt          # Python dependencies
├── 🔧 .env.example             # Environment configuration template
├── 🔧 .env                     # Environment variables (create from .env.example)
├── 📖 README.md                # Project documentation
├── 🗃️ chroma_db/              # ChromaDB vector database (auto-created)
│   ├── chroma.sqlite3          # SQLite database file
│   └── [collection-folders]/   # Vector embeddings storage
├── 📁 venv/                    # Python virtual environment (auto-created)
└── 📁 __pycache__/             # Python cache files (auto-created)
```

## 🚀 Installation Steps

### Step 1: Clone the Repository
```bash
git clone <your-repository-url>
cd policy-regulation-explainer-chatbot
```

### Step 2: Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
# Check Python version (3.8+ required)
python --version

# Verify key packages
pip list | grep streamlit
pip list | grep google-generativeai
pip list | grep chromadb
pip list | grep langchain
```

## ⚙️ Configuration Instructions

### Environment Setup

1. **Create Environment File**
   ```bash
   # Copy the example environment file
   cp .env.example .env
   ```

2. **Configure API Key**
   Edit the `.env` file and add your Google API key:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   CHROMA_DB_PATH=chroma_db
   COLLECTION_NAME=policy_documents
   GEMINI_MODEL=gemini-2.0-flash
   CHUNK_SIZE=1000
   CHUNK_OVERLAP=200
   ```

3. **Alternative Configuration Methods**
   - **System Environment Variable**: Set `GOOGLE_API_KEY` in your system environment
   - **Streamlit Secrets**: Configure in `.streamlit/secrets.toml` for web deployment
   - **Runtime Configuration**: The application will prompt for API key if not found

### Database Configuration

The application uses ChromaDB for persistent storage with the following default settings:
- **Database Location**: `./chroma_db/`
- **Collection Name**: `policy_documents`
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Space**: Cosine similarity

### Advanced Configuration

Configure RAG parameters in `.env` file or modify `config.py`:
```python
# Document chunking settings
CHUNK_SIZE = 1000          # Characters per chunk
CHUNK_OVERLAP = 200        # Overlap between chunks

# Retrieval settings
DEFAULT_K = 5              # Number of documents to retrieve
SIMILARITY_THRESHOLD = 0.8 # Relevance threshold
MAX_FILE_SIZE_MB = 10      # Maximum PDF file size

# Model settings
GEMINI_MODEL = "gemini-2.0-flash"  # Google Gemini model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

## 🎯 Usage Guide / How to Run

### Starting the Application

1. **Activate Virtual Environment**
   ```bash
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

2. **Run the Application**
   
   **Web Interface (Recommended):**
   ```bash
   python main.py --web
   ```
   
   **Or run Streamlit directly:**
   ```bash
   streamlit run web.py --server.port=8504
   ```

3. **Access the Interface**
   - Open your browser and navigate to `http://localhost:8504`
   - The application will automatically initialize the database

### Command Line Interface

The application also supports terminal-based operations:

```bash
# Upload a PDF document
python main.py --upload document.pdf

# Ask a question
python main.py --query "What does clause 5.2 mean?"

# Show database statistics
python main.py --stats

# Clear database
python main.py --clear

# Show help
python main.py --help
```

### Using the Application

#### 1. Document Upload and Processing
- Click **"Choose a PDF file"** in the upload section
- Select your policy document, regulation, or legal text
- Click **"Process Document"** to add it to the database
- Wait for processing confirmation

#### 2. Asking Questions
Try these example questions:
- *"What does clause 5.2 mean in simple terms?"*
- *"Does this insurance policy cover accidental damage?"*
- *"Summarize the eligibility requirements"*
- *"What is the claims process?"*
- *"What are the key terms and conditions?"*

#### 3. Viewing Results
- Read the AI-generated response in plain English
- Expand **"Source Documents"** to see citations
- Review relevance scores and source content

#### 4. Database Management
- The system automatically manages database health
- View database status and statistics in the sidebar
- Database initialization and recovery happen automatically
- **Clear Database**: Use the "Clear Database" button to remove all documents
  - Two-step confirmation prevents accidental deletion
  - Shows document count and database size before clearing
  - Automatically reinitializes the database after clearing

### Performance Testing

Run comprehensive performance tests to analyze system performance:

```bash
# Run performance analysis with current data
python test_performance.py --show-current

# Analyze custom performance data
python test_performance.py --input performance_report.json --output summary.md
```

**Performance Metrics Tracked:**
- Vector search response times
- Document processing speeds
- Memory usage patterns
- Embedding generation performance
- Database storage rates
- End-to-end query processing times
- System resource utilization
- Component initialization times

**Performance Testing Features:**
- Live performance testing of all RAG components
- Automated benchmark generation with recommendations
- Historical performance data analysis
- Performance rating system (Excellent/Good/Acceptable/Poor)
- Comprehensive system health checks
- Memory and CPU usage monitoring


## ✨ Features

### Core Features
- **📄 PDF Document Processing**: Upload and process policy documents, regulations, and legal texts
- **🤖 Intelligent Q&A**: Natural language question answering with contextual understanding
- **💾 Persistent Storage**: Local ChromaDB vector database for document persistence
- **📚 Source Citations**: View exact document sections used for each response with relevance scores
- **🔄 Automated Database Management**: Automatic health monitoring and recovery
- **🗑️ Database Clear Functionality**: Safe database clearing with two-step confirmation
- **📊 Database Statistics**: Real-time database metrics and health monitoring
- **🎨 Modern UI**: Clean, responsive Streamlit interface
- **💻 Dual Interface**: Both web interface and command-line interface support

### Advanced Features
- **🧠 RAG Pipeline**: Complete retrieval-augmented generation implementation
- **🔍 Semantic Search**: HuggingFace embeddings with cosine similarity search
- **⚡ Real-time Processing**: Efficient document chunking and vector storage
- **🛡️ Error Handling**: Robust error handling with graceful fallbacks and user feedback
- **📊 Performance Testing**: Built-in performance analysis and benchmarking tools
- **🔧 Configurable Parameters**: Environment-based configuration for all RAG settings
- **📈 Performance Monitoring**: Detailed performance metrics and optimization recommendations

### Technical Features
- **🚀 Google Gemini 2.0 Flash**: Latest AI model for high-quality responses
- **📈 Scalable Architecture**: Modular design with separate components for database, RAG, and web interface
- **🔒 Secure Configuration**: Environment-based API key management with multiple fallback options
- **🌐 Cross-platform**: Works on Windows, macOS, and Linux
- **📱 Responsive Design**: Mobile-friendly Streamlit interface
- **🔄 Automatic Recovery**: Database connection recovery and component initialization
- **📊 Performance Analytics**: Comprehensive performance testing and analysis capabilities

## 🔧 Troubleshooting

### Common Issues

**1. Google API Key Issues**
```bash
# Error: Google API Key not found
# Solution: Check your .env file or environment variables
echo $GOOGLE_API_KEY  # Linux/macOS
echo %GOOGLE_API_KEY%  # Windows
```

**2. ChromaDB Connection Issues**
```bash
# Error: Database connection failed
# Solution: Clear and reinitialize database
python main.py --clear
```

**3. PDF Processing Errors**
```bash
# Error: Failed to process PDF
# Solutions:
# - Check file size (max 10MB)
# - Ensure PDF contains readable text
# - Try a different PDF file
```

**4. Memory Issues**
```bash
# Error: Out of memory during processing
# Solutions:
# - Reduce CHUNK_SIZE in config
# - Process smaller documents
# - Restart the application
```

**5. Performance Issues**
```bash
# Run performance diagnostics
python test_performance.py --test-live

# Check system resources
python test_performance.py --benchmark
```

### System Requirements

- **Python**: 3.8 or higher
- **Memory**: Minimum 4GB RAM (8GB recommended)
- **Storage**: 1GB free space for database and models
- **Internet**: Required for initial model downloads and API calls

## 👨‍💻 Author Information

**Arin Dewangan**
- 📧 Email: arin@cybsinnovations.com
- 💼 GitHub: https://github.com/arindewangan
- 🌟 LinkedIn: https://www.linkedin.com/in/arin-dewangan/


*Thanks for exploring my project, Please email to arin@cybsinnovations.com for any questions or feedback.*