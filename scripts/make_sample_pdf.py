from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

c = canvas.Canvas("docs/sample.pdf", pagesize=letter)
c.setFont("Helvetica", 14)
c.drawString(72, 720, "RAGFuse – Sample PDF")
c.setFont("Helvetica", 11)
c.drawString(72, 700, "This PDF exists to test PDF ingestion in RAGFuse.")
c.drawString(72, 684, "Features: pluggable providers, CLI, API, hybrid search.")
c.showPage()
c.save()
print("Wrote docs/sample.pdf")
