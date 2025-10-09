import os
import chromadb
from chromadb.config import Settings
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma
from config import Config

class SimpleDatabase:
    def __init__(self):
        self.db_path = Config.CHROMA_DB_PATH
        self.collection_name = Config.COLLECTION_NAME
        self.client = None
        self.collection = None
    
    def connect(self):
        try:
            self.client = chromadb.PersistentClient(
                path=self.db_path,
                settings=Settings(anonymized_telemetry=False, allow_reset=True)
            )
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
            except:
                self.collection = self.client.create_collection(
                    name=self.collection_name, metadata={"hnsw:space": "cosine"}
                )
            return True
        except:
            return False
    
    def get_document_count(self):
        try:
            return self.collection.count() if self.collection else 0
        except:
            return 0
    
    def clear_all(self):
        try:
            if self.client and self.collection:
                self.client.delete_collection(name=self.collection_name)
                self.collection = self.client.create_collection(
                    name=self.collection_name, metadata={"hnsw:space": "cosine"}
                )
                return True
        except:
            pass
        return False
    
    def get_database_size(self):
        try:
            if os.path.exists(self.db_path):
                size = sum(os.path.getsize(os.path.join(dirpath, filename))
                          for dirpath, dirnames, filenames in os.walk(self.db_path)
                          for filename in filenames)
                return round(size / (1024 * 1024), 2)
        except:
            pass
        return 0

class VectorStore:
    def __init__(self, embeddings, db):
        self.embeddings = embeddings
        self.db = db
        self.vectorstore = None
    
    def initialize(self):
        try:
            if not self.db.connect():
                return False
            self.vectorstore = Chroma(
                client=self.db.client,
                collection_name=self.db.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.db.db_path
            )
            return True
        except:
            return False
    
    def add_documents(self, documents):
        return self.vectorstore.add_documents(documents)
    
    def similarity_search_with_score(self, query, k=None):
        k = k or Config.DEFAULT_K
        return self.vectorstore.similarity_search_with_score(query, k=k)
    
    def reset(self):
        if self.db.clear_all():
            self.vectorstore = Chroma(
                client=self.db.client,
                collection_name=self.db.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.db.db_path
            )
            return True
        return False