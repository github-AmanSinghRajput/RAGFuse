from ragfuse.config import RAGConfig
from ragfuse.pipeline import RAGPipeline

cfg = RAGConfig.from_sources()
pipe = RAGPipeline(cfg)

# ingest a PDF or TXT (or pass raw text)
report = pipe.add_documents(["docs/sample.txt"])
print(report)

resp = pipe.ask("What is RAG?")
print(resp.answer)
print([s.metadata.get("source") for s in resp.sources])
