#!/usr/bin/env python3
"""
Policy Regulation Explainer - Terminal Interface
Usage: 
  python main.py --web                    # Launch web interface
  python main.py --upload <pdf_file>      # Upload PDF to database
  python main.py --query "your question"  # Ask question
  python main.py --clear                  # Clear database
  python main.py --stats                  # Show database stats
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import warnings

# Suppress Streamlit warnings when running in terminal mode
warnings.filterwarnings("ignore", message=".*ScriptRunContext.*")
warnings.filterwarnings("ignore", message=".*streamlit run.*")
os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"

from rag_system import PolicyExplainerRAG

def check_requirements():
    try:
        import streamlit, google.generativeai, langchain, chromadb, sentence_transformers
        return True
    except ImportError as e:
        print(f"X Missing package: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def launch_web():
    print("Starting Policy Regulation Explainer Web Interface...")
    print("=" * 50)
    
    if not check_requirements():
        sys.exit(1)
    
    if Path(".env").exists():
        print("✓ .env file found")
    else:
        print("! Google API key not found - configure in .env file")
    
    print("Launching Streamlit app...")
    print("URL: http://localhost:8504")
    print("Press Ctrl+C to stop")
    print("=" * 50)
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "web.py", "--server.port=8504", "--server.address=localhost", "--browser.gatherUsageStats=false"])
    except KeyboardInterrupt:
        print("\nShutting down gracefully...")
    except Exception as e:
        print(f"X Error launching app: {e}")
        sys.exit(1)

def init_rag():
    """Initialize RAG system for terminal use"""
    print("Initializing RAG system...")
    
    rag = PolicyExplainerRAG()
    
    # Initialize components
    if not rag.initialize_components():
        print("X Failed to initialize components")
        return None
    
    # Setup database
    if not rag.setup_database():
        print("X Failed to setup database")
        return None
    
    print("✓ RAG system initialized successfully")
    return rag

def upload_pdf(file_path):
    """Upload PDF file to database"""
    if not Path(file_path).exists():
        print(f"X File not found: {file_path}")
        return
    
    if not file_path.lower().endswith('.pdf'):
        print("X File must be a PDF")
        return
    
    rag = init_rag()
    if not rag:
        return
    
    print(f"Processing: {file_path}")
    
    # Create a mock uploaded file object
    class MockUploadedFile:
        def __init__(self, file_path):
            self.name = Path(file_path).name
            with open(file_path, 'rb') as f:
                self._content = f.read()
            self.size = len(self._content)
        
        def getvalue(self):
            return self._content
    
    mock_file = MockUploadedFile(file_path)
    chunks_added = rag.process_pdf(mock_file)
    
    if chunks_added > 0:
        print(f"✓ Successfully added {chunks_added} chunks to database")
    else:
        print("X Failed to process PDF")

def ask_question(query):
    """Ask a question and get answer"""
    rag = init_rag()
    if not rag:
        return
    
    print(f"Question: {query}")
    print("Searching for relevant documents...")
    
    relevant_docs = rag.retrieve_relevant_chunks(query)
    
    if not relevant_docs:
        print("! No relevant documents found. Upload a document first.")
        return
    
    print(f"Found {len(relevant_docs)} relevant document chunks")
    print("Generating answer...")
    
    response = rag.generate_response(query, relevant_docs)
    
    print("\n" + "="*60)
    print("ANSWER:")
    print("="*60)
    print(response)
    print("="*60)
    
    print(f"\nSOURCES ({len(relevant_docs)} documents):")
    for i, (doc, score) in enumerate(relevant_docs):
        source = doc.metadata.get('source', 'Unknown')
        print(f"{i+1}. {source} (Relevance: {1-score:.2f})")
        print(f"   Preview: {doc.page_content[:100]}...")
        print()

def show_stats():
    """Show database statistics"""
    rag = init_rag()
    if not rag:
        return
    
    stats = rag.get_database_stats()
    
    print("DATABASE STATISTICS")
    print("=" * 30)
    print(f"Documents: {stats['total_documents']}")
    print(f"Size: {stats['database_size_mb']:.1f} MB")
    print(f"Connected: {'✓ Yes' if stats['database_connected'] else 'X No'}")

def clear_database():
    """Clear all documents from database"""
    rag = init_rag()
    if not rag:
        return
    
    print("! This will delete all documents from the database.")
    confirm = input("Are you sure? (y/N): ").lower().strip()
    
    if confirm == 'y':
        success, message = rag.clear_database()
        if success:
            print("✓ Database cleared successfully")
        else:
            print(f"X Failed to clear database: {message}")
    else:
        print("X Operation cancelled")

def main():
    parser = argparse.ArgumentParser(description="Policy Regulation Explainer")
    parser.add_argument("--web", action="store_true", help="Launch web interface")
    parser.add_argument("--upload", type=str, help="Upload PDF file to database")
    parser.add_argument("--query", type=str, help="Ask a question")
    parser.add_argument("--clear", action="store_true", help="Clear database")
    parser.add_argument("--stats", action="store_true", help="Show database statistics")
    
    args = parser.parse_args()
    
    # Check requirements first
    if not check_requirements():
        sys.exit(1)
    
    if args.web:
        launch_web()
    elif args.upload:
        upload_pdf(args.upload)
    elif args.query:
        ask_question(args.query)
    elif args.clear:
        clear_database()
    elif args.stats:
        show_stats()
    else:
        # No arguments provided, show help
        parser.print_help()
        print("\nExamples:")
        print("  python main.py --web")
        print("  python main.py --upload document.pdf")
        print('  python main.py --query "What does clause 5.2 mean?"')
        print("  python main.py --stats")
        print("  python main.py --clear")

if __name__ == "__main__":
    main()