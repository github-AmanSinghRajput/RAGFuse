# PostgreSQL (pgvector)

RAGFuse can store chunks in a PostgreSQL database you already run, through the [pgvector](https://github.com/pgvector/pgvector) extension.

## Install

```bash
pip install "ragfuse-ai[pgvector]"
```

You need PostgreSQL with pgvector **0.8 or newer**.

## Connect

```ini
RAGFUSE_VECTOR_STORE_PROVIDER=pgvector
RAGFUSE_VECTOR_STORE_PGVECTOR_URL=postgresql://user:password@localhost:5432/mydb
```

Special characters in the password must be URL-encoded (`@` is `%40`). Options go at the end, for example `?sslmode=require`.

**To try it with Docker:**

```bash
docker run -d --name pgvector -p 5432:5432 -e POSTGRES_PASSWORD=change-me pgvector/pgvector:1.0.0-pg18
```

```ini
RAGFUSE_VECTOR_STORE_PGVECTOR_URL=postgresql://postgres:change-me@localhost:5432/postgres
```

**Permissions.** The user needs to create tables. RAGFuse also turns the extension on if it is off; if the user may not do that, run this once as an owner:

```sql
CREATE EXTENSION vector;
```

## What it creates

One table per collection, named `ragfuse_<collection>`, on first use:

| Column | Holds |
|---|---|
| `id` | the chunk's ID |
| `content` | its text |
| `metadata` | source, position and any field you attach, as JSONB |
| `embedding` | its vector, with an HNSW index (cosine) |
| `search` | the words of the text, for hybrid search |

They are normal tables, so your backups cover them and you can query them with SQL.

## Notes

- **Filters** work as on every store, for example `--filter source=notes.txt` or `{"year": {"$gte": 2024}}`. An index on `metadata` covers "equals" and "in" filters on any field.
- **Hybrid search:** `--hybrid` or `--alpha 0.3` blends PostgreSQL full-text search with vector search. A chunk matches on any word of the question, and more matching words rank higher. Words are reduced to their stem with PostgreSQL's English rules, so "refunds" finds "refund". Text in other languages is matched word for word.
- **Embedding model:** a collection holds vectors of one length. Opening it with a model of another length is an error that names both.
- **Long vectors:** pgvector indexes up to 2,000 dimensions. With a model that makes longer ones, searches compare every chunk: exact, but slow for large collections. RAGFuse logs a warning.
- **Connection poolers** such as PgBouncer are fine: RAGFuse uses no prepared statements.

## What we tested

The store's tests run against pgvector 1.0.0 on PostgreSQL 18 on every CI run, and passed on pgvector 0.8.1 with PostgreSQL 17. Hosted services weren't tested; one of the tests covers an extension installed in its own schema, the way Supabase does it.
