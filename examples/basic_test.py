from ragfuse.embeddings.huggingface import HuggingFaceEmbeddingProvider
from ragfuse.retrievers.chroma import ChromaVectorStore

texts = [
    "AI is transforming the software industry.",
    "LangChain helps build LLM applications easily.",
    "Chroma is an open-source vector database."
]

metadatas = [{"source": "doc1"}, {"source": "doc2"}, {"source": "doc3"}]

# Step 1: Create embedding model
embedder = HuggingFaceEmbeddingProvider()

# Step 2: Create vector store and store embeddings
chroma = ChromaVectorStore(collection_name="test_docs")
chroma.build(texts, metadatas, embedder.embedding_model)

# Step 3: Query the knowledge base
results = chroma.similarity_search("What is LangChain?", k=2)
for doc in results:
    print(f">>> {doc.page_content} (source: {doc.metadata['source']})")
