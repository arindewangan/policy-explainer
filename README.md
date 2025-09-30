# 📜 Policy & Regulation Explainer Chatbot

A powerful RAG (Retrieval-Augmented Generation) based chatbot that helps users understand complex policy documents, regulations, and legal texts in simple, plain English. Built with Streamlit and powered by Google Gemini AI, this application provides intelligent document analysis with automated database management and persistent storage.

## 📖 Project Description

This application solves the common problem of understanding complex legal and policy documents by providing an intelligent chatbot interface. Users can upload PDF documents and ask questions in natural language to receive clear, contextual explanations with source citations. The system uses advanced RAG techniques to retrieve relevant document sections and generate accurate, easy-to-understand responses.

**Key Capabilities:**
- Upload and process PDF policy documents, regulations, and legal texts
- Ask questions in natural language and receive clear explanations
- View source citations showing exactly which document sections were used
- Persistent local database for storing processed documents
- Automated database health monitoring and recovery
- Modern, responsive web interface

## 🔧 Prerequisites and Dependencies

### System Requirements
- **Operating System**: Windows, macOS, or Linux
- **Python**: Version 3.8 or higher
- **Memory**: 4GB+ RAM recommended
- **Storage**: 2GB+ free disk space
- **Internet**: Required for initial setup and AI model access

### Required API Keys
- **Google API Key**: For Gemini AI model access
  - Obtain from [Google AI Studio](https://makersuite.google.com/app/apikey)
  - Ensure Gemini API access is enabled

### Core Dependencies
- `streamlit` - Web application framework
- `google-generativeai` - Google Gemini AI integration
- `langchain` - Document processing and RAG pipeline
- `chromadb` - Vector database for document storage
- `sentence-transformers` - Text embeddings
- `pypdf` - PDF document processing
- `python-dotenv` - Environment variable management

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
   streamlit run app.py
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
- View database status in the diagnostics section
- Database initialization and recovery happen automatically

### Troubleshooting Common Issues

**Issue: "Google API Key not found"**
- Solution: Ensure API key is set in `.env` file or environment variables
- Verify the key is valid and has Gemini API access

**Issue: "Error processing PDF"**
- Solution: Ensure PDF is not password-protected
- Try with a different PDF file
- Check file size (large files may take longer)

**Issue: "Database connection error"**
- Solution: Restart the application (automatic recovery will trigger)
- Check available disk space
- Ensure write permissions in the project directory

**Issue: "No relevant documents found"**
- Solution: Ensure documents are uploaded and processed
- Try rephrasing your question
- Verify question relates to uploaded content

## ✨ Features

### Core Features
- **📄 PDF Document Processing**: Upload and process policy documents, regulations, and legal texts
- **🤖 Intelligent Q&A**: Natural language question answering with contextual understanding
- **💾 Persistent Storage**: Local ChromaDB database for document persistence
- **📚 Source Citations**: View exact document sections used for each response
- **🔄 Automated Database Management**: Automatic health monitoring and recovery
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

## 🤝 Contributing Guidelines

We welcome contributions to improve the Policy & Regulation Explainer Chatbot! Please follow these guidelines:

### Getting Started
1. **Fork the Repository**: Create a fork of the project on GitHub
2. **Clone Your Fork**: `git clone <your-fork-url>`
3. **Create a Branch**: `git checkout -b feature/your-feature-name`

### Development Process
1. **Set Up Development Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. **Make Your Changes**
   - Follow existing code style and conventions
   - Add comments for complex logic
   - Ensure backward compatibility

3. **Test Your Changes**
   - Test with various PDF documents
   - Verify database functionality
   - Check error handling scenarios

4. **Submit a Pull Request**
   - Provide clear description of changes
   - Include screenshots for UI changes
   - Reference any related issues

### Code Standards
- **Python Style**: Follow PEP 8 guidelines
- **Documentation**: Add docstrings for new functions
- **Error Handling**: Include appropriate try-catch blocks
- **Security**: Never commit API keys or sensitive data

### Areas for Contribution
- 🐛 Bug fixes and error handling improvements
- ✨ New features and functionality
- 📚 Documentation improvements
- 🎨 UI/UX enhancements
- ⚡ Performance optimizations
- 🧪 Test coverage expansion

## 📄 License Information

This project is licensed under the **MIT License**.

### MIT License Summary
- ✅ **Commercial Use**: You can use this software commercially
- ✅ **Modification**: You can modify the source code
- ✅ **Distribution**: You can distribute the software
- ✅ **Private Use**: You can use the software privately
- ❗ **Liability**: The software is provided "as is" without warranty
- ❗ **Attribution**: You must include the original license and copyright notice

### Full License Text
```
MIT License

Copyright (c) 2024 Arin Dewangan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 👨‍💻 Author Information

**Arin Dewangan**
- 🚀 Developer and Creator of Policy & Regulation Explainer Chatbot
- 💡 Passionate about making complex legal documents accessible through AI
- 🔧 Expertise in RAG systems, document processing, and AI applications

### Connect
- 📧 Email: [Contact through GitHub Issues]
- 💼 GitHub: [Repository Issues and Discussions]
- 🌟 Project: Policy & Regulation Explainer Chatbot

---

## 🚀 Quick Start Summary

```bash
# 1. Clone and setup
git clone <repository-url>
cd policy-regulation-explainer-chatbot
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
echo "GOOGLE_API_KEY=your_key_here" > .env

# 4. Run application
streamlit run app.py
```

**🎉 Ready for production!** This application is fully functional and ready for deployment in hackathons, demos, or production environments.

---

*Built with ❤️ by Arin Dewangan | Powered by Google Gemini AI & Streamlit*