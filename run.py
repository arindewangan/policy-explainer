#!/usr/bin/env python3
"""
Launch script for Policy Regulation Explainer Chatbot
"""

import os
import sys
import subprocess
from pathlib import Path

def check_requirements():
    """Check if all requirements are installed"""
    try:
        import streamlit
        import google.generativeai
        import langchain
        import chromadb
        import sentence_transformers
        print("✅ All required packages are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def check_api_key():
    """Check if Google API key is configured"""
    if os.getenv("GOOGLE_API_KEY"):
        print("✅ Google API key found in environment")
        return True
    
    if Path(".env").exists():
        print("✅ .env file found")
        return True
    
    print("⚠️  Google API key not found")
    print("Please either:")
    print("1. Set GOOGLE_API_KEY environment variable")
    print("2. Create .env file with GOOGLE_API_KEY=your_key")
    print("3. Enter API key in the app sidebar")
    return False

def main():
    """Main launch function"""
    print("🚀 Starting Policy Regulation Explainer Chatbot...")
    print("=" * 50)
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Check API key (warning only)
    check_api_key()
    
    print("=" * 50)
    print("🌐 Launching Streamlit app...")
    print("📱 The app will open in your default browser")
    print("🔗 URL: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the server")
    print("=" * 50)
    
    # Launch Streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port=8501",
            "--server.address=localhost",
            "--browser.gatherUsageStats=false"
        ])
    except KeyboardInterrupt:
        print("\n👋 Shutting down gracefully...")
    except Exception as e:
        print(f"❌ Error launching app: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()