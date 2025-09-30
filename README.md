# 📜 Policy & Regulation Explainer Chatbot

A powerful RAG-based chatbot that helps users understand complex policy documents, regulations, and legal texts in simple, plain English.

## 🚀 Features

- **PDF Upload & Processing**: Upload policy documents, insurance policies, regulations, etc.
- **Intelligent Q&A**: Ask questions in natural language and get clear explanations
- **Persistent Database**: Documents are stored locally for future queries
- **Source Citations**: See exactly which parts of the document were used to answer your question
- **Modern UI**: Clean, responsive interface built with Streamlit
- **Google Gemini AI**: Powered by Google's latest Gemini model for accurate responses

## 🛠️ Tech Stack

- **Frontend**: Streamlit (responsive web interface)
- **LLM**: Google Gemini 1.5 Flash
- **Vector Database**: ChromaDB (persistent local storage)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Document Processing**: LangChain + PyPDF
- **RAG Pipeline**: Custom implementation with enhanced chunking

## 📋 Prerequisites

- Python 3.8 or higher
- Google API Key (for Gemini model)
- 4GB+ RAM recommended
- 2GB+ free disk space

## 🔧 Installation

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd policy-regulation-explainer-chatbot
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Get Google API Key
1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create a new API key
3. Copy the key for the next step

### 5. Configure Environment
Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_google_api_key_here
```

Alternatively, you can enter the API key directly in the app's sidebar.

## 🚀 Running the Application

### Local Development
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Production Deployment

#### Streamlit Cloud
1. Push your code to GitHub
2. Connect your repo to [Streamlit Cloud](https://streamlit.io/cloud)
3. Add your `GOOGLE_API_KEY` in the secrets management

#### Docker (Optional)
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

## 📖 Usage Guide

### 1. Upload Documents
- Click "Choose a PDF file" in the upload section
- Select your policy document, regulation, or legal text
- Click "Process Document" to add it to the database

### 2. Ask Questions
Try these example questions:
- "What does clause 5.2 mean?"
- "Does this insurance cover accidental damage?"
- "Summarize the eligibility rules in simple English"
- "What are the key terms and conditions?"
- "What is the claims process?"

### 3. View Sources
- Expand the "Source Documents" section to see which parts of the document were used
- Each source shows relevance score and content preview

## 🔧 Configuration

### Database Settings
- Database location: `./chroma_db/`
- Collection name: `policy_documents`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

### RAG Parameters
- Chunk size: 1000 tokens
- Chunk overlap: 200 tokens
- Retrieval count: 5 documents
- Relevance threshold: 0.8

### Customization
You can modify these settings in the `PolicyExplainerRAG` class:
```python
# In app.py
chunk_size=1000,           # Adjust chunk size
chunk_overlap=200,         # Adjust overlap
k=5,                      # Number of documents to retrieve
score_threshold=0.8       # Relevance threshold
```

## 🐛 Troubleshooting

### Common Issues

**1. "Google API Key not found"**
- Ensure your API key is set in environment variables or entered in the sidebar
- Check that the key is valid and has Gemini API access

**2. "Error processing PDF"**
- Ensure the PDF is not password-protected
- Try with a different PDF file
- Check file size (large files may take longer)

**3. "Database connection error"**
- Clear the database using the sidebar button
- Restart the application
- Check disk space availability

**4. "No relevant documents found"**
- Ensure you've uploaded and processed at least one document
- Try rephrasing your question
- Check if the question relates to the uploaded content

### Performance Tips
- For large documents, processing may take 1-2 minutes
- The first query after startup may be slower due to model loading
- Use specific questions for better results

## 📊 Database Management

### View Database Status
Check the sidebar for:
- Database initialization status
- Number of documents stored
- Collection accessibility

### Clear Database
Use the "Clear Database" button in the sidebar to:
- Remove all stored documents
- Reset the vector database
- Free up disk space

## 🔒 Security & Privacy

- All documents are processed and stored locally
- No data is sent to external services except for AI inference
- API keys are handled securely through environment variables
- Database files are stored in the local `chroma_db` directory

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section above
2. Search existing GitHub issues
3. Create a new issue with detailed description

## 🎯 Roadmap

- [ ] Support for multiple file formats (Word, Excel, etc.)
- [ ] Multi-language support
- [ ] Advanced search filters
- [ ] Document comparison features
- [ ] API endpoints for integration
- [ ] Batch document processing

---

**Ready for production!** 🚀 This application is fully functional and ready for deployment in hackathons, demos, or production environments.