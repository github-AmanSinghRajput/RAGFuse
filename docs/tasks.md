# Implementation Plan (Updated)

## Phase 1 – Core Foundations & MVP

**Goal**: Minimal working RAG pipeline with pluggable providers, both API & local.

- [x] 1. Set up core project infrastructure and dependencies

  - Configure pyproject.toml with all required dependencies (langchain, chromadb, sentence-transformers, fastapi, tqdm, typer, PyYAML, pydantic, etc.)
  - Create proper package structure with **init**.py files and imports
  - Set up dev dependencies (pytest, black, mypy, pre-commit)
  - _Requirements: 10.1, 10.2_

- [x] 2. Implement base interfaces and data models

  - Create core data models: Document, RAGResponse, EmbeddingResult, LLMResponse, RAGConfig
  - Define abstract base classes: EmbeddingProvider, VectorStore, DocumentProcessor, LLMProvider
  - Implement exception hierarchy: RAGFuseError + subclasses
  - Add type hints and docstrings for all interfaces
  - _Requirements: 7.5, 9.4_

- [x] 3. Implement configuration system (moved earlier from task 15)

  - Load from environment variables, YAML files, and Python dictionaries
  - Validate provider names & required parameters
  - Merge configs with precedence: dict < YAML < env
  - Clear errors if API key or model missing
  - _Requirements: 7.3, 7.4, 7.5_

- [x] 4. Implement Hugging Face embedding provider (local + HF Inference API)

  - HuggingFaceEmbeddings implementing EmbeddingProvider interface
  - Support sentence-transformers models with configurable names
  - Batch processing for multiple documents
  - Error handling for model loading & embedding generation
  - _Requirements: 1.3, 1.4, 7.1_

- [x] 5. Implement ChromaDB vector store

  - ChromaStore implementing VectorStore interface
  - Document storage, similarity search, deletion ops
  - Metadata handling & persistence config for local dev
  - _Requirements: 2.1, 2.4, 2.5_

- [x] 6. Implement document processors

  - PDFProcessor for PDFs, TextProcessor for plain text
  - Configurable chunking strategy
  - Preserve metadata during processing
  - _Requirements: 1.1, 1.2, 1.4_

- [x] 7. Implement OpenAI LLM provider (first API LLM)

  - OpenAILLM implementing LLMProvider interface
  - Support multiple models (gpt-4, gpt-4o, gpt-3.5)
  - Streaming & non-streaming responses
  - Token usage tracking
  - _Requirements: 3.2, 3.3, 3.4_

- [x] 8. Create core RAGPipeline class (wire to new interfaces/config)
  - Orchestrate processing, embedding, and retrieval
  - Provider-agnostic initialization from RAGConfig
  - add_documents(), ask() methods
  - _Requirements: 4.1, 4.2, 4.3, 4.4_

## Phase 2 – Developer UX & CLI/REST

**Goal**: Make the MVP usable from terminal & API.

- [x] 9. Implement simple Python API with progress indicators

  - Add progress bars for document processing using tqdm
  - Implement status callbacks for long-running operations
  - Create helper methods for common configurations
  - Add validation for user inputs and clear error messages
  - Write examples demonstrating the simple API usage
  - _Requirements: 4.5, 5.4_

- [x] 10. Create CLI tool interface

  - Implement ragfuse CLI command with subcommands (init, ingest, ask, serve)
  - Create configuration file support (YAML/JSON) for CLI operations
  - Add progress indicators and status updates for CLI operations
  - Implement proper error handling and help messages
  - Write integration tests for CLI functionality
  - _Requirements: 5.1, 5.2, 5.3, 5.5_

- [x] 11. Implement FastAPI REST server
  - Create FastAPI application with /ingest and /query endpoints
  - Implement file upload handling for document ingestion
  - Add JSON request/response models with proper validation
  - Include error handling with appropriate HTTP status codes
  - Add health check endpoint and basic monitoring
  - Write API integration tests using FastAPI test client
  - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_

- [x] 11a. API request-scoped config overrides — COMPLETE ✅
  - Support `collection` and `persist_dir` overrides on /ingest and /query
  - Support `filters` JSON param on /query for metadata filtering
  - README updated with examples

- [x] 11b. CLI metadata filters — COMPLETE ✅
  - Add `--filter key=value` (repeatable) and `--filter-json` to `ragfuse ask`
  - Pass filters through pipeline to vector stores

## Phase 3 – More Providers

**Goal**: Support more vector stores & LLMs (API + local).

- [x] 12. Add Pinecone vector store support — COMPLETE ✅

  - Create PineconeStore class implementing VectorStore interface
  - Implement connection management with API key authentication
  - Add index creation and management functionality
  - Include namespace support for multi-tenant usage
  - Write unit tests with mocked Pinecone client
  - _Requirements: 2.2, 2.5, 7.3_

- [x] 13. Add Weaviate vector store support — COMPLETE ✅

  - Create WeaviateStore class implementing VectorStore interface
  - Implement schema management and class creation
  - Add support for both cloud and self-hosted Weaviate instances
  - Include metadata filtering and hybrid search capabilities (BM25+vector hybrid & metadata filters optional)
  - Write unit tests with mocked Weaviate client
  - _Requirements: 2.3, 2.5, 7.3_

- [x] 13a. Hybrid gating — COMPLETE ✅
  - Only enable hybrid path for stores that advertise `supports_hybrid` (e.g., Weaviate)
  - Prevents accidental over-filtering on Chroma/Pinecone

- [x] 13b. Purge hooks across stores — COMPLETE ✅
  - Chroma: `clear()` wipes collection
  - Pinecone: `purge_namespace()` deletes namespace
  - Weaviate: `purge_all()` drops & recreates class

- [ ] 14. Add local Hugging Face LLM support

  - Create HuggingFaceLLM class implementing LLMProvider interface
  - Add support for text-generation models from Hugging Face Hub
  - Implement GPU acceleration detection and usage
  - Include model caching and memory management
  - Write unit tests with small test models
  - _Requirements: 3.3, 7.2_

- [ ] 15. Add additional API-based LLMs
  - Implement Anthropic Claude, Google Gemini, Mistral, Groq, Cohere providers
  - Create unified config & registry integration
  - Add provider auto-detection based on available API keys
  - Write unit tests for each LLM provider
  - _Requirements: 7.2, 3.3_

## Phase 4 – Advanced Features

**Goal**: Make RAGFuse powerful for multiple scenarios.

- [ ] 16. Implement pre-built chain templates

  - Create SummarizationChain, ComplianceQnAChain, CustomPromptChain
  - Add parameter customization (temperature, max_tokens) for each chain type
  - Write unit tests for each chain template
  - _Requirements: 8.1, 8.2, 8.3, 8.4_

- [ ] 17. Advanced document processing

  - Add MarkdownProcessor, DocxProcessor, metadata extraction
  - Implement support for custom document processors through plugin interface
  - Write unit tests for advanced document processing
  - _Requirements: 1.5, 7.4_

- [ ] 18. Multi-step chain workflows
  - Implement workflow composition, intermediate result storage
  - Create workflow templates for common multi-step scenarios
  - Include workflow state management and error recovery
  - Write integration tests for complex workflows
  - _Requirements: 8.5_

## Phase 5 – Production Readiness

**Goal**: Security, performance, deployment, distribution.

- [ ] 19. Logging & resilience

  - Implement structured logging, retries (tenacity), circuit breaker
  - Add retry logic with exponential backoff for external API calls
  - Create user-friendly error messages for common failure scenarios
  - Write tests for error handling scenarios
  - _Requirements: 3.5, 3.6, 5.5, 6.6_

- [ ] 20. Security & privacy

  - Implement API key validation, rate limiting, audit logging
  - Add input sanitization and validation for all endpoints
  - Add data retention and deletion policies
  - _Requirements: 6.6, 7.3_

- [ ] 21. Performance optimization & caching

  - Implement Redis caching, connection pooling, batch ops
  - Optimize batch processing for large document collections
  - Add performance monitoring and alerting
  - _Requirements: 4.5, 9.5_

- [ ] 21a. Avoid double-embedding with Chroma
  - Skip precompute when using Chroma (store-level embedding bound)
  - Benchmark impact and document behavior

- [x] 21b. Streaming support (every LLM provider)
  - `ask_stream()`, `ragfuse ask` and `POST /query/stream`
  - A provider without streaming answers in one piece

- [ ] 22. Deployment

  - Add Docker multi-stage builds, Kubernetes manifests, health checks
  - Create deployment documentation and best practices guide
  - Add metrics collection and monitoring endpoints
  - _Requirements: 10.1, 10.2_

- [ ] 23. Testing & documentation

  - Create unit tests for all core components with >80% coverage
  - Write Jupyter notebook examples, sample scripts, README, API docs, CONTRIBUTING
  - Set up continuous integration with automated testing
  - Add performance benchmarks for critical operations
  - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 10.3, 10.4, 10.5_

- [ ] 24. PyPI release
  - Finalize package metadata, versioning, automated publishing, changelog
  - Create distribution builds and test installation
  - Add package signing and security verification
  - _Requirements: 10.1, 10.2_
