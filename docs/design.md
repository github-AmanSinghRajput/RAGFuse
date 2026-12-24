# RAGFuse Design Document

## Overview

RAGFuse is OCR, search and AI answers in one Python toolkit. Each layer has one job and can be swapped, so you can use the high-level pipeline as it is or replace a single part.

The system is built around three steps:
1. **Read**: turn files, scans and images into text, with headings and tables kept
2. **Search**: store that text in any supported vector database, and find passages by meaning, keywords and filters, with optional reranking
3. **Answer**: have the chosen LLM write an answer from those passages and return it with its sources

## Architecture

### High-Level Architecture

```mermaid
graph TB
    A[Documents] --> B[Document Processor]
    S[Scans and images] --> O[OCR]
    O --> B
    B --> C[Embedding Generator]
    C --> D[Vector Database]
    E[User Query] --> F[RAG Pipeline]
    F --> D
    D --> G[Retriever]
    G --> H[LLM Chain]
    H --> I[Response with Sources]
    
    subgraph "RAGFuse Core"
        O
        B
        C
        F
        G
        H
    end
    
    subgraph "Storage Backends"
        D1[ChromaDB]
        D2[Pinecone]
        D3[Weaviate]
        D4[Qdrant]
        D5[PostgreSQL pgvector]
        D --> D1
        D --> D2
        D --> D3
        D --> D4
        D --> D5
    end
    
    subgraph "Interfaces"
        J[Python API]
        K[CLI Tools]
        L[REST API]
    end
    
    F --> J
    F --> K
    F --> L
```

### Component Architecture

The system follows a plugin-based architecture where each major component can be swapped or extended:

```mermaid
graph LR
    A[RAGPipeline] --> B[EmbeddingProvider]
    A --> C[VectorStore]
    A --> D[DocumentProcessor]
    A --> E[LLMProvider]
    
    B --> B1[HuggingFaceEmbeddings]
    
    C --> C1[ChromaStore]
    C --> C2[PineconeStore]
    C --> C3[WeaviateStore]
    C --> C4[QdrantStore]
    C --> C5[PgVectorStore]
    
    D --> D1[PDFProcessor]
    D --> D2[TextProcessor]
    D --> D3[DocxProcessor]
    D --> D4[ImageProcessor]
    
    E --> E1[OpenAI (incl. LM Studio)]
    E --> E2[Ollama (native)]
    E -. coming .-> E3[HF Local]
```

Note: LM Studio runs an OpenAI-compatible server; in RAGFuse it is used via the `OpenAI` LLM provider with `RAGFUSE_LLM_API_BASE_URL` (OpenAI-compatible). Ollama is a native provider implemented in `ragfuse/llms/ollama_llm.py` and selectable via `RAGFUSE_LLM_PROVIDER=ollama`.

## Components and Interfaces

### 1. Core Pipeline (`ragfuse.pipeline`)

**RAGPipeline Class**
- Main entry point for users
- Orchestrates document ingestion, storage, and querying
- Provides simple interface: `add_documents()`, `ask()`, `configure()`

```python
class RAGPipeline:
    def __init__(
        self,
        embedding_provider: str = "huggingface",
        vector_store: str = "chroma",
        llm_provider: str = "openai",
        config: Optional[Dict] = None
    )
    
    def add_documents(self, documents: List[Union[str, Path, Document]]) -> None
    def ask(self, question: str, **kwargs) -> RAGResponse
    def configure(self, **kwargs) -> None
    def get_similar_documents(self, query: str, k: int = 5) -> List[Document]
```

### 2. Embedding Providers (`ragfuse.embeddings`)

**Base Interface**
```python
class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]
    
    @abstractmethod
    def embed_query(self, text: str) -> List[float]
    
    @abstractmethod
    def get_dimension(self) -> int
```

**Implementations**
- `HuggingFaceEmbeddings`: Uses sentence-transformers models
- `OpenAIEmbeddings`: Uses OpenAI's embedding API
- `CohereEmbeddings`: Uses Cohere's embedding API

### 3. Vector Stores (`ragfuse.retrievers`)

**Base Interface**
```python
class VectorStore(ABC):
    @abstractmethod
    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None
    
    @abstractmethod
    def similarity_search(self, query_embedding: List[float], k: int = 5) -> List[Document]
    
    @abstractmethod
    def delete_documents(self, document_ids: List[str]) -> None
    
    @abstractmethod
    def get_collection_stats(self) -> Dict[str, Any]
```

**Implementations**
- `ChromaStore`: Local development, file-based storage
- `PineconeStore`: Cloud-based, production-ready
- `WeaviateStore`: Enterprise, self-hosted option

### 4. Document Processors (`ragfuse.utils.processors`)

**Base Interface**
```python
class DocumentProcessor(ABC):
    @abstractmethod
    def process(self, source: Union[str, Path, bytes]) -> List[Document]
    
    @abstractmethod
    def supports_format(self, format: str) -> bool
```

**Implementations**
- `PDFProcessor`: Extracts text from PDF files using PyPDF2/pdfplumber
- `TextProcessor`: Handles plain text files with chunking
- `MarkdownProcessor`: Preserves markdown structure
- `DocxProcessor`: Handles Microsoft Word documents

### 5. LLM Providers (`ragfuse.chains`)

**Base Interface**
```python
class LLMProvider(ABC):
    @abstractmethod
    def generate_response(
        self, 
        query: str, 
        context_documents: List[Document],
        **kwargs
    ) -> LLMResponse
```

**Chain Templates**
- `SummarizationChain`: Optimized for document summarization
- `QAChain`: Standard question-answering with citations
- `ComplianceChain`: Specialized for regulatory/policy questions
- `CustomPromptChain`: User-defined prompt templates

### 6. API Layer (`ragfuse.api`)

**FastAPI Server**
```python
# Endpoints
POST /ingest - Upload and process documents
POST /query - Ask questions against knowledge base
GET /collections - List available collections
DELETE /collections/{id} - Remove document collections
GET /health - Service health check
```

**CLI Interface**
```bash
ragfuse init --config-file config.yaml
ragfuse ingest --path ./documents --collection my-docs
ragfuse ask "What is the leave policy?" --collection my-docs
ragfuse serve --host 0.0.0.0 --port 8000
```

## Data Models

### Core Data Structures

```python
@dataclass
class Document:
    content: str
    metadata: Dict[str, Any]
    doc_id: Optional[str] = None
    source: Optional[str] = None
    chunk_index: Optional[int] = None

@dataclass
class RAGResponse:
    answer: str
    sources: List[Document]
    confidence_score: float
    processing_time: float
    metadata: Dict[str, Any]

@dataclass
class EmbeddingResult:
    embeddings: List[List[float]]
    dimension: int
    model_name: str
    processing_time: float

@dataclass
class LLMResponse:
    text: str
    tokens_used: int
    model_name: str
    finish_reason: str
    metadata: Dict[str, Any]
```

### Configuration Schema

```python
@dataclass
class RAGConfig:
    # Embedding settings
    embedding_provider: str = "huggingface"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Vector store settings
    vector_store: str = "chroma"
    vector_store_config: Dict[str, Any] = field(default_factory=dict)
    
    # LLM settings
    llm_provider: str = "openai"
    llm_model: str = "gpt-3.5-turbo"
    temperature: float = 0.1
    max_tokens: int = 1000
    
    # Processing settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_documents_per_query: int = 5
    
    # API settings
    api_key_openai: Optional[str] = None
    api_key_pinecone: Optional[str] = None
    api_key_cohere: Optional[str] = None
```

## Error Handling

### Exception Hierarchy

```python
class RAGFuseError(Exception):
    """Base exception for RAGFuse"""
    pass

class DocumentProcessingError(RAGFuseError):
    """Raised when document processing fails"""
    pass

class EmbeddingError(RAGFuseError):
    """Raised when embedding generation fails"""
    pass

class VectorStoreError(RAGFuseError):
    """Raised when vector store operations fail"""
    pass

class LLMError(RAGFuseError):
    """Raised when LLM operations fail"""
    pass

class ConfigurationError(RAGFuseError):
    """Raised when configuration is invalid"""
    pass
```

### Error Handling Strategy

1. **Graceful Degradation**: When possible, provide fallback options
2. **Detailed Logging**: Use structured logging with context
3. **User-Friendly Messages**: Convert technical errors to actionable messages
4. **Retry Logic**: Implement exponential backoff for transient failures
5. **Circuit Breaker**: Prevent cascade failures in distributed components

### Retry and Resilience

```python
class RetryConfig:
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True
```

## Testing Strategy

### Unit Testing

- **Component Isolation**: Each component tested independently with mocks
- **Interface Compliance**: All implementations tested against base interfaces
- **Edge Cases**: Comprehensive testing of error conditions and edge cases
- **Performance**: Basic performance benchmarks for critical paths

### Integration Testing

- **End-to-End Workflows**: Complete document ingestion to query response
- **Database Integration**: Real database connections with test data
- **API Testing**: FastAPI endpoints with various input scenarios
- **CLI Testing**: Command-line interface with different configurations

### Test Data and Fixtures

```python
# Test document collection
test_documents = [
    "sample_policy.pdf",
    "technical_manual.md", 
    "company_handbook.docx"
]

# Mock responses for external APIs
mock_openai_response = {
    "choices": [{"text": "Sample response"}],
    "usage": {"total_tokens": 150}
}
```

### Performance Testing

- **Embedding Speed**: Benchmark different models and batch sizes
- **Vector Search**: Query performance across different database sizes
- **Memory Usage**: Monitor memory consumption during large document processing
- **Concurrent Users**: API server performance under load

### Quality Gates

- Minimum 80% test coverage
- All tests pass in CI/CD pipeline
- Performance benchmarks within acceptable ranges
- Security scan passes (dependency vulnerabilities)
- Code quality metrics (complexity, maintainability)

## Security Considerations

### Data Protection

- **API Keys**: Secure storage and rotation of external service keys
- **Document Content**: Encryption at rest for sensitive documents
- **Network Traffic**: HTTPS/TLS for all external communications
- **Access Control**: Role-based access for multi-tenant deployments

### Input Validation

- **File Upload**: Validate file types, sizes, and content
- **Query Sanitization**: Prevent injection attacks in queries
- **Configuration**: Validate all configuration parameters
- **Rate Limiting**: Prevent abuse of API endpoints

### Privacy Considerations

- **Data Retention**: Configurable document retention policies
- **Anonymization**: Options to strip PII from documents
- **Audit Logging**: Track all document access and modifications
- **Compliance**: GDPR, CCPA compliance features

## Deployment Architecture

### Local Development

```yaml
# docker-compose.yml
services:
  ragfuse:
    build: .
    ports:
      - "8000:8000"
    environment:
      - VECTOR_STORE=chroma
      - EMBEDDING_MODEL=all-MiniLM-L6-v2
    volumes:
      - ./data:/app/data
```

### Production Deployment

```yaml
# Kubernetes deployment example
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ragfuse-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ragfuse-api
  template:
    spec:
      containers:
      - name: ragfuse
        image: ragfuse:latest
        env:
        - name: VECTOR_STORE
          value: "pinecone"
        - name: PINECONE_API_KEY
          valueFrom:
            secretKeyRef:
              name: ragfuse-secrets
              key: pinecone-api-key
```

### Scaling Considerations

- **Horizontal Scaling**: Stateless API servers behind load balancer
- **Database Sharding**: Partition documents across multiple vector stores
- **Caching**: Redis cache for frequently accessed embeddings
- **Async Processing**: Background job queue for document ingestion

## Performance Optimization

### Embedding Optimization

- **Batch Processing**: Process multiple documents simultaneously
- **Model Caching**: Keep embedding models in memory
- **GPU Acceleration**: CUDA support for faster embedding generation
- **Quantization**: Reduced precision models for faster inference

### Vector Search Optimization

- **Index Tuning**: Optimize vector database indices for query patterns
- **Approximate Search**: Use HNSW or similar algorithms for large datasets
- **Filtering**: Pre-filter documents before vector search when possible
- **Caching**: Cache frequent query results

### Memory Management

- **Streaming Processing**: Process large documents in chunks
- **Connection Pooling**: Reuse database connections
- **Garbage Collection**: Explicit cleanup of large objects
- **Memory Monitoring**: Track and alert on memory usage patterns
