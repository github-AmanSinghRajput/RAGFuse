# Qdrant

RAGFuse can store chunks in Qdrant through the official `qdrant-client`.

## Install

```bash
pip install "ragfuse-ai[qdrant]"
```

## Pick a mode

**Embedded (no server).** Chunks live in a local folder, like Chroma. Good for scripts, notebooks and the CLI.

```ini
RAGFUSE_VECTOR_STORE_PROVIDER=qdrant
# Optional. Default: ./qdrant_db
RAGFUSE_VECTOR_STORE_QDRANT_PATH=./qdrant_db
```

Embedded mode lets one process open the folder at a time. A second one gets an error that says so. For `ragfuse serve`, or several processes at once, run a server.

**A Qdrant server on your machine (Docker):**

```bash
docker run -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

```ini
RAGFUSE_VECTOR_STORE_PROVIDER=qdrant
RAGFUSE_VECTOR_STORE_QDRANT_URL=http://localhost:6333
```

**Qdrant Cloud:** create a cluster and an API key in the Qdrant Cloud console, then:

```ini
RAGFUSE_VECTOR_STORE_PROVIDER=qdrant
RAGFUSE_VECTOR_STORE_QDRANT_URL=https://<cluster-id>.<region>.cloud.qdrant.io:6333
RAGFUSE_VECTOR_STORE_QDRANT_API_KEY=<your key>
```

## Notes

- **Collection name:** `RAGFUSE_VECTOR_STORE_COLLECTION` (or `--collection`) is used as the Qdrant collection name as is. RAGFuse creates it on first use, with cosine distance and the embedding model's dimension. Reopening it with a model of another dimension is an error that names both.
- **Filters:** the shared filter language works as on every store, for example `--filter source=notes.txt` or `{"chunk_index": {"$gte": 2}}`. On a server, RAGFuse indexes `source` and `chunk_index` for you. For large collections, add a [payload index](https://qdrant.tech/documentation/concepts/indexing/#payload-index) for any other field you filter on.
- **IDs:** chunk IDs that aren't UUIDs (for example your own `doc-1`) are kept. RAGFuse stores them alongside a stable UUID, because Qdrant needs one.
- **Hybrid search** (`--hybrid` / `--alpha`) works on PostgreSQL and Weaviate. On Qdrant, `ask` uses vector search.

## What we tested

The store's tests run in embedded mode on every CI run. The same tests also passed against a Qdrant 1.20.4 server, along with `ragfuse ingest`, `ask` (with filters) and `purge` in both modes.
