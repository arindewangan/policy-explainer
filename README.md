# 📜 Policy & Regulation Explainer Chatbot

This application solves the common problem of understanding complex legal and policy documents by providing an intelligent chatbot interface. Users can upload PDF documents and ask questions in natural language to receive clear, contextual explanations with source citations. The system uses advanced RAG techniques to retrieve relevant document sections and generate accurate, easy-to-understand responses.

**Key Capabilities:**
- Upload and process PDF policy documents, regulations, and legal texts
- Ask questions in natural language and receive clear explanations
- View source citations showing exactly which document sections were used
- Persistent local database for storing processed documents
- Automated database health monitoring and recovery
- Modern, responsive web interface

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
├── 📄 app.py                    # Main Streamlit application
├── 🚀 run.py                    # Launch script with dependency checking
├── 📊 test_performance.py       # Performance testing and benchmarking
├── 📋 requirements.txt          # Python dependencies
├── 🔧 .env.example             # Environment configuration template
├── 📖 README.md                # Project documentation
└── 🗃️ chroma_db/              # ChromaDB vector database (auto-created)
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
# Check Python version
python --version

# Verify key packages
pip list | grep streamlit
pip list | grep google-generativeai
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
   ```

3. **Alternative Configuration Methods**
   - **System Environment Variable**: Set `GOOGLE_API_KEY` in your system environment
   - **Runtime Configuration**: The application will prompt for API key if not found

### Database Configuration

The application uses ChromaDB for persistent storage with the following default settings:
- **Database Location**: `./chroma_db/`
- **Collection Name**: `policy_documents`
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`

### Advanced Configuration

Modify RAG parameters in the application code if needed:
```python
# Document chunking settings
chunk_size = 1000          # Characters per chunk
chunk_overlap = 200        # Overlap between chunks

# Retrieval settings
k = 5                      # Number of documents to retrieve
score_threshold = 0.8      # Relevance threshold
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
   ```bash
   python run.py
   ```

3. **Access the Interface**
   - Open your browser and navigate to `http://localhost:8501`
   - The application will automatically initialize the database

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


## ✨ Features

### Core Features
- **📄 PDF Document Processing**: Upload and process policy documents, regulations, and legal texts
- **🤖 Intelligent Q&A**: Natural language question answering with contextual understanding
- **💾 Persistent Storage**: Local ChromaDB database for document persistence
- **📚 Source Citations**: View exact document sections used for each response
- **🔄 Automated Database Management**: Automatic health monitoring and recovery
- **🗑️ Database Clear Functionality**: Safe database clearing with confirmation
- **📊 Database Statistics**: Real-time database metrics and health monitoring
- **🎨 Modern UI**: Clean, responsive Streamlit interface

### Advanced Features
- **🧠 RAG Pipeline**: Advanced retrieval-augmented generation for accurate responses
- **🔍 Semantic Search**: Vector-based document retrieval with relevance scoring
- **⚡ Real-time Processing**: Instant responses with efficient caching
- **🛡️ Error Handling**: Robust error handling with graceful fallbacks
- **📊 Database Diagnostics**: Real-time database status monitoring
- **🔧 Configurable Parameters**: Customizable chunking and retrieval settings

### Technical Features
- **🚀 Google Gemini Integration**: Latest AI model for high-quality responses
- **📈 Scalable Architecture**: Efficient document processing and storage
- **🔒 Secure Configuration**: Environment-based API key management
- **🌐 Cross-platform**: Works on Windows, macOS, and Linux
- **📱 Responsive Design**: Mobile-friendly interface

## 👨‍💻 Author Information

**Arin Dewangan**
- 📧 Email: arin@cybsinnovations.com
- 💼 GitHub: https://github.com/arindewangan
- 🌟 LinkedIn: https://www.linkedin.com/in/arin-dewangan/


*Thanks for exploring my project, Please email to arin@cybsinnovations.com for any questions or feedback.*