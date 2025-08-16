from docx import Document

doc = Document()
doc.add_heading("RAGFuse – Sample DOCX", level=1)
doc.add_paragraph(
    "RAGFuse is a modular toolkit for Retrieval-Augmented Generation (RAG). "
    "It supports multiple vector stores (Chroma, Pinecone, Weaviate) and LLM providers. "
    "This file is just a quick sample used for ingestion tests."
)
table = doc.add_table(rows=2, cols=2)
table.cell(0,0).text = "Key"
table.cell(0,1).text = "Value"
table.cell(1,0).text = "Feature"
table.cell(1,1).text = "Hybrid search + CLI"
doc.save("docs/sample.docx")
print("Wrote docs/sample.docx")
