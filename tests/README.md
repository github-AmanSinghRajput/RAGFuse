# Tests

This directory contains the test suite for RAGFuse.

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=ragfuse

# Run specific test module
pytest tests/test_embeddings.py
```

## Test Structure

- `test_embeddings.py` - Tests for embedding functionality
- `test_retrievers.py` - Tests for retrieval components
- `test_chains.py` - Tests for processing chains
- `test_api.py` - Tests for API endpoints
- `test_utils.py` - Tests for utility functions

## Writing Tests

Follow pytest conventions and include both unit and integration tests.