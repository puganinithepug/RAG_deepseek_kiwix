#!/usr/bin/env python
# coding: utf-8

# In[9]:
import numpy
import csv
import hashlib
from pydantic import BaseModel
import requests
# Core components
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path

# Embeddings & Vector stores
# embedding model
from sentence_transformers import SentenceTransformer
# from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# LLM
from langchain_ollama import OllamaLLM

# Prompts

from langchain_core.prompts import PromptTemplate

# Callbacks (optional, for streaming)
from langchain_core.callbacks.manager import CallbackManager
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

import os
import zipfile

from bs4 import BeautifulSoup
import importlib

import subprocess

from langchain_core.embeddings import Embeddings

import kiwix_server

importlib.reload(kiwix_server)
from kiwix_server import KiwixServer

from concurrent.futures import ThreadPoolExecutor, as_completed

# configure settings 
class RAGConfig(BaseModel):
    """Configuration for RAG pipeline"""
    zim_library_path: str = ""
    vectorstore_path: str = "./data/vectorstore"
    meta_file : str = "docstore.txt"
    llm_model: str = "deepseek-coder"
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "all-distilroberta-v1"
    #"all-MiniLM-L6-v2"
    #https://www.sbert.net/docs/sentence_transformer/pretrained_models.html
    kiwix_base_url: str = ""  # Added
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_docs: int = 3
    max_tokens: int = 700

class SentenceTransformerEmbeddings(Embeddings):
    """Wrapper to make SentenceTransformer compatible with LangChain"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed search docs."""
        return self.model.encode(texts, convert_to_tensor=False).tolist()
    
    def embed_query(self, text: str) -> list[float]:
        """Embed query text."""
        return self.model.encode(text, convert_to_tensor=False).tolist()

class DocumentLoader:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.kiwix_base_url = config.kiwix_base_url

    def zim_dump(self, article, fpath, zim_name):
        # Skip stylesheets, images, fonts, etc.            
        # Extract articles using show --url instead of content
        content_result = subprocess.run(
            ["zimdump", "show", "--url", article, "--", fpath],
            capture_output=True,
            text=False,
            timeout=300
        )

        if content_result.returncode != 0:
            return None
        
        # Try UTF-8 first, fall back to latin-1
        try:
            text_content = content_result.stdout.decode('utf-8')
        except UnicodeDecodeError:
            try: 
                text_content = content_result.stdout.decode('utf-8', errors='replace')
            except UnicodeDecodeError:
                try:
                    text_content = content_result.stdout.decode('latin-1')
                except UnicodeDecodeError:
                    return None  # Skip articles we can't decode
        # Skip documents with too many replacement characters

        if not text_content:  # Add after decoding
            return None
        
        replacement_ratio = text_content.count('\ufffd') / len(text_content)
        if replacement_ratio > 0.1:  # Skip if >10% corrupted
            return None

        soup = BeautifulSoup(text_content, 'html.parser')
        text = soup.get_text(separator=' ', strip=True)
        text = ' '.join(text.split())
        
        return Document(
            page_content=text,
            metadata={
                "source": zim_name,
                "title": article
            }
        )
            

    def load(self, doc_list):
        docs = []
        excluded_extensions = {'.css', '.js', '.jpg', '.png', '.gif', '.svg', '.woff', '.ttf'}
        try:
            response = requests.get(f"{self.kiwix_base_url}/")
            print(f"✓ Connected to Kiwix server")
        except Exception as e:
            print(f"✗ Cannot connect to Kiwix server: {e}")
            return docs
        for zim_name in doc_list:
            print(f"\nLoading {zim_name}...")
            fpath = os.path.join(self.config.zim_library_path, zim_name)
            docs_before = len(docs)
            
            try:
                # List all articles in the ZIM file
                result = subprocess.run(
                    ["zimdump", "list", fpath],
                    capture_output=True,
                    text=True,
                    timeout=None
                )
                
                if result.returncode != 0:
                    print(f"  ✗ Error: {result.stderr}")
                    continue
                
                articles = [a.strip() for a in result.stdout.split('\n') if a.strip()]
                print(f"  Found {len(articles)} articles")

                filtered_articles = [
                    a for a in articles 
                    if not any(a.endswith(ext) for ext in excluded_extensions)
                ]
                print(f"  After filtering: {len(filtered_articles)} articles")

                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = {executor.submit(self.zim_dump, article, fpath, zim_name): article for article in filtered_articles}
                    for future in as_completed(futures):
                        doc = future.result()
                        if doc:
                            docs.append(doc)

                
                extracted = len(docs) - docs_before
                print(f"  ✓ Extracted {extracted} documents from {zim_name}")
            
            except Exception as e:
                print(f"  ✗ Error processing {zim_name}: {e}")
        
        print(f"Total documents loaded: {len(docs)}")
        return docs
    

# text 
class TextSplit:
    def __init__(self, config: RAGConfig):
        self.config = config

    def split(self, docs):
        #Uses config.chunk_size and config.chunk_overlap here
        splitter = RecursiveCharacterTextSplitter(
        chunk_size=self.config.chunk_size,
        chunk_overlap=self.config.chunk_overlap,
        separators=["\n\n", "\n", " ", ""])
        chunks = splitter.split_documents(docs)
        return chunks

class VecStoremanager:
    def __init__(self, config: RAGConfig):
        self.config = config
        # Use the custom wrapper instead of raw SentenceTransformer
        self.model = SentenceTransformerEmbeddings(self.config.embedding_model)
        self.meta_file = config.meta_file

    def get_vectorstore_path(self, doc_list):
        """Generate unique cache name based on documents."""
        doc_hash = hashlib.md5('_'.join(sorted(doc_list)).encode()).hexdigest()
        return os.path.join(self.config.vectorstore_path, f"vectorstore_{doc_hash}")

    def create_vecstore(self, chunks, cache_path):
        print(f"Total chunks to embed: {len(chunks)}")
        
        if not chunks:
            print("ERROR: No chunks to embed!")
            return None
        
        try:
            vectorstore = FAISS.from_documents(chunks, self.model)
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            vectorstore.save_local(cache_path)  
            print(f"✓ Vectorstore created with {len(chunks)} chunks")
            return vectorstore
            
        except Exception as e:
            print(f"✗ Error creating vectorstore: {e}")
            return None

    # def load_vecstore(self):
    #     return FAISS.load_local(
    #         self.config.vectorstore_path, 
    #         self.model,
    #         allow_dangerous_deserialization=True
    #     )

    def load_or_create(self, chunks, doc_list):
        cache_path = self.get_vectorstore_path(doc_list)
        
        if os.path.exists(cache_path):
            print(f"✓ Loaded vectorstore for {', '.join(doc_list)}")
            return FAISS.load_local(cache_path, self.model, allow_dangerous_deserialization=True)
        
        print(f"Creating new vectorstore for {', '.join(doc_list)}...")
        vectorstore = self.create_vecstore(chunks, cache_path)
        
        if vectorstore is None:
            print("✗ Failed to create vectorstore")
            return None
        
        return vectorstore

    def get_docs(self, doc_list):
        # track docs in vectorstore
        # create doc if it doesnt exist
        meta_file = self.meta_file
        meta_path = Path(meta_file)

        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.touch()

        existing_docs=set()

        with open(meta_file, 'r') as f:
            reader = csv.reader(f)
            existing_docs = {row[0] for row in reader if row and len(row) > 0}
            
        with open(meta_file, 'a') as f:
            writer = csv.writer(f)
            for d in doc_list:
                if d not in existing_docs:
                    writer.writerow([d])
        return meta_file, meta_path

# retrieval chain - queries vectorstore with top_k_docs
#Uses config.top_k_docs
class RetrieverChain:
    def __init__(self, vectorstore, config: RAGConfig):
        self.config = config
        self.vectorstore = vectorstore


    def retrieve(self, query):
        #config.top_k_docs
        if not self.vectorstore:
            raise ValueError("Vectorstore not initialized. Run pipeline.setup() first.")

        retrieved_docs = self.vectorstore.similarity_search(
            query,
            k=self.config.top_k_docs
        )
        return retrieved_docs


# LLM wrapper - connect to ollama_base_url
# Uses config.llm_model, config.ollama_base_url, config.max_tokens
class LLMWrapper:
    def __init__(self, config: RAGConfig):
        self.config = config
    
    def generate(self, prompt):
        llm = OllamaLLM(
        model=self.config.llm_model,
        base_url=self.config.ollama_base_url,
        num_predict=self.config.max_tokens,
        callbacks=CallbackManager([StreamingStdOutCallbackHandler()])
        )
        return llm.invoke(prompt)

# RAG prompt template
#Generic, no config needed
#Takes RAGConfig as parameter
class MyPromptTemplate:
    def create_prompt(self, docs, query):
        context = "\n\n".join([doc.page_content for doc in docs])
        template = """Use the following context to answer the question. 
    If the context doesn't contain relevant information, say so.
    
    Context: {context}
    Question: {question}
    Answer:"""
        return template.format(context=context, question=query)


class RAGPipeline:
    # initialize all previosuly declared classes
    def __init__(self, config: RAGConfig):
        self.config = config
        self.loader = DocumentLoader(config)
        self.splitter = TextSplit(config)
        self.vectorstore_mgr = VecStoremanager(config)
        self.retriever = RetrieverChain(None, config)
        self.llm = LLMWrapper(config)
        self.prompt_template = MyPromptTemplate()
    
    def get_meta_file(self, doc_list):
        return self.vectorstore_mgr.get_docs(doc_list)
        
    def setup(self, doc_list):
        docs = self.loader.load(doc_list)
        if not docs:
            print("✗ No documents loaded! Check Kiwix server and document list.")
            return False
        
        print("Splitting documents into chunks...")
        chunks = self.splitter.split(docs)
        print(f"✓ Created {len(chunks)} chunks")
        
        if not chunks:
            print("✗ No chunks created! Check text splitter.")
            return False

        try:
            vectors = self.vectorstore_mgr.load_or_create(chunks, doc_list)
            print("loaded vectorstore")

            if not vectors:
                raise ValueError("Vectorstore creation failed")
            self.retriever = RetrieverChain(vectors, self.config)
        
        except Exception as e:
            print(f"✗ Vectorstore error: {e}")
            return False
        
        print("✓ Pipeline ready")
        return True

            
    def query(self, query):
        if not query or not query.strip():
            print("Query cannot be empty")
            return None

        retrieved = self.retriever.retrieve(query)
        print(f"Retrieved {len(retrieved)} documents:")
        for i, doc in enumerate(retrieved):
            print(f"\n--- Doc {i+1} ---")
            print(f"Source: {doc.metadata.get('source')}")
            print(f"Title: {doc.metadata.get('title')}")
            print(f"Content preview: {doc.page_content[:200]}...")
    
        prompt = self.prompt_template.create_prompt(retrieved, query)
        print("prompt query")

        answer = self.llm.generate(prompt)
        print("have answer from llm")

        return answer

    def get_doc_list(self):
        print("Select relevant documents to query, 1 for doc-1, 12 for doc-1 and doc-2, etc:")
        data=1
        doc_list=[]
        new_list=[]
        for file in os.listdir(self.config.zim_library_path):
            if file.endswith(".zim"):
                doc_list.append(file)
                fname = f"{file}-{data}"
                print(fname)
                data+=1

        print("Enter docs to search: eg. 1 or 12 or 123")      
        inp=input("")
        if not inp.strip():
            print("No selection made")
            return self.get_doc_list()  # Ask again
            
        nums = [int(n)for n in list(inp)]
        #print(nums)
        for n in nums:
            if 1 <= n <= len(doc_list):
                new_list.append(doc_list[n-1])
            else:
                print(f"Invalid selection: {n}")
        
        print(new_list)
        return new_list 

        
def main():
    server = KiwixServer(port=8080, library_path="/mnt/f/library/*.zim")
    
    try:
        if server.start():
        
            config = RAGConfig()
            print("done config")
            pipeline = RAGPipeline(config)
            print("pipeline created")
            
            doc_list=pipeline.get_doc_list()
        
            if not doc_list:
                print("No docs")
                return

            if not pipeline.setup(doc_list):
                print("pipeline setup issues")
                return
                
            print("pipeline setup")

            metaf = pipeline.get_meta_file(doc_list)[0]
            print("To get list of docs in vector store query 'docs' ")
            while True:
                input_query = input("Q: ")
                if input_query.lower() =='exit':
                    break
                # list of docs in vector store
                elif input_query.lower()=='docs':
                        try:
                            with open(metaf, 'r') as f:
                                reader = csv.reader(f)
                                for row in reader:
                                    print(row)
                        except FileNotFoundError:
                            print("No documents tracked yet")
                else:         
                    try:
                        answer = pipeline.query(input_query)
                        print("A: ")
                        print(answer)
                    except Exception as e:
                        print(f"Error processing query: {e}")
                        continue
    finally:
        server.stop()
        return


if __name__ == "__main__":
         main()

