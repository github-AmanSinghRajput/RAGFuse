from ragfuse.pipeline import RAGPipeline, RAGPipelineConfig

rag = RAGPipeline(
    RAGPipelineConfig(
        collection_name="company_docs",
        persist_directory="./chroma_db",
        chunk_size=1000,
        chunk_overlap=200,
    )
)

rag.add_documents([
    "Employees are entitled to 20 days of annual leave.",
    "LangChain helps build LLM applications easily."
], assume_text=True)

response = rag.ask("What is our leave policy?", k=3)

print("\nAnswer:", response["answer"])
print("\nSources:")
for src in response["sources"]:
    print(" -", src)
