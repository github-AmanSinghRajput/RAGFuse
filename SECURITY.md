# Security

## Reporting a vulnerability

Please report security issues privately through GitHub:
**Security → Report a vulnerability** on this repository
(https://github.com/github-AmanSinghRajput/RAGFuse/security/advisories/new).

Include what you found, how to reproduce it and the version you tested.
Please don't open a public issue for a vulnerability.

## Supported versions

Security fixes go into the latest release on PyPI (`ragfuse-ai`).

## Dependencies

Every dependency's lower bound sits at or above the release that fixed its known advisories.
CI audits the installed dependency tree against the OSV and PyPI advisory databases on every
push and once a week, and Dependabot proposes updates.

Advisories with no fixed release yet, and why they don't reach RAGFuse users:

| Package | Advisories | Why RAGFuse is not exposed |
|---|---|---|
| `chromadb` (all versions to 1.5.9) | PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815 | All four affect Chroma's own HTTP server (`chroma run`): its `/api/v2` endpoints and multi-tenant permission checks. RAGFuse runs Chroma in-process on local files and never starts that server. |
| `orjson` 3.13.0 (latest) | PYSEC-2026-4403 to PYSEC-2026-4406 | No fixed release exists yet. RAGFuse does not call orjson; it arrives through chromadb, langsmith and pinecone. The CI audit ignores these IDs only until a fixed orjson ships, then they come off the list. |
| `pillow` 13.0.0 (latest) | CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9) | The flaw is in `PIL.ImageMath`. Pillow arrives only with the `ocr` extra, through Docling; neither RAGFuse nor Docling uses `ImageMath`. Ignored until a fixed Pillow ships. |

## Running the REST API safely

- The server listens on `127.0.0.1` by default. Serve a network only with
  `RAGFUSE_API_AUTH_ENABLED=true` and a strong `RAGFUSE_API_AUTH_TOKEN`.
- Without a token, the server refuses requests that a browser sends from another website, so a page you
  visit can't add files to a server on your machine or spend its LLM credit.
- Callers can pick a collection name but never a directory on the server.
- Turn on `RAGFUSE_API_TRUST_PROXY_HEADERS` only behind a reverse proxy that sets `X-Forwarded-For`.
- Terminate TLS in a reverse proxy or your hosting platform.
