# Scanned PDFs and images (OCR)

A scanned PDF is a picture of each page with no text inside, so a normal PDF
reader finds nothing to index there. The `ocr` extra reads those pages, and
PNG and JPEG images, with [Docling](https://github.com/docling-project/docling),
IBM's open-source document converter:

- Docling's layout model finds the text blocks, headings and tables on the
  page and puts them in reading order.
- [RapidOCR](https://github.com/RapidAI/RapidOCR) reads the words, on ONNX Runtime.
- Everything installs with pip: no Tesseract or other system program.

```bash
pip install "ragfuse-ai[ocr]"
```

## How RAGFuse uses it

- **Typed PDF pages** keep the fast text reader, so a PDF with a text layer
  ingests as quickly as before.
- **Pages with no text layer** (scans, photos of paper) go to Docling, which
  reads the whole page. Consecutive scanned pages go in one call, and the text
  lands in page order next to the typed pages.
- **PNG and JPEG files** go to Docling directly.

There is nothing to configure: once the extra is installed, scanned pages and
images are read.

To see the text of a scan, print it. This needs no database, LLM or API key:

```bash
ragfuse read contract.pdf
ragfuse read contract.pdf --out contract.md
```

To ask about your files, ingest them first:

```bash
ragfuse ingest contract.pdf receipt.jpg whiteboard.png
ragfuse ask "When is the total due on the receipt?"
```

Docling downloads its models from Hugging Face the first time it reads a
scanned page or an image: about 1 GB, kept in the Hugging Face cache
(`~/.cache/huggingface`). After that it works offline, including with
`HF_HUB_OFFLINE=1`. RAGFuse loads the models once per process and reuses them,
so the REST server pays the start-up cost once, not on every upload.

## Where on the page a passage came from

Every passage from a PDF keeps its page number, typed or scanned. A passage that
was read by OCR also keeps the spots on the page it came from.

```python
import json

for passage in pipe.get_similar_documents("How long is the fan guaranteed?"):
    print(passage.metadata["source"], passage.metadata.get("page"))
    for spot in json.loads(passage.metadata.get("spots", "[]")):
        left, top, right, bottom = spot["box"]
        print(spot["page"], left, top, right, bottom)
```

- `page` is the page the passage starts on, counted from 1. `last_page` is there
  only when the passage runs on to a later page.
- `spots` is JSON text, because not every vector store can keep a list. Each
  spot is one text block or table: its page, and a box as fractions of the page
  width and height from the top left corner. Multiply by the size of your page
  picture to draw it.
- A PNG or JPEG file has spots and no `page`. Typed pages have a `page` and no
  spots.
- Files stored before this version get both when you ingest them again.

## REST API

Answers carry the same information in `passages`, one entry for each passage
the answer was built from:

```json
{
  "answer": "The fan is guaranteed for 5 years [Doc 1].",
  "sources": ["boiler.pdf"],
  "passages": [
    {
      "source": "boiler.pdf",
      "page": 1,
      "spots": [{"page": 1, "box": [0.0994, 0.3, 0.8936, 0.445]}]
    }
  ]
}
```

The server accepts PDF, Office, web page, Markdown and text uploads by default. Scanned PDFs
already work once the extra is installed. To accept images too, add them to the
allowlist:

```bash
RAGFUSE_API_ALLOWED_UPLOAD_EXTENSIONS=.txt,.md,.pdf,.docx,.html,.htm,.pptx,.xlsx,.png,.jpg,.jpeg
```

The server checks that each upload's first bytes match its extension (a PNG must
start like a PNG, a JPEG like a JPEG). A server without the `ocr` extra answers
image uploads with `400 Image uploads need OCR, which is not installed on this
server.`

## Without the extra

| Input | What happens |
|---|---|
| A PDF with some scanned pages | The typed pages are indexed. A warning names the file, how many pages were skipped, and the install command. |
| A PNG or JPEG file | `ragfuse ingest` stops with `Could not ingest: note.png: reading images needs OCR. Install it with: pip install "ragfuse-ai[ocr]"` (exit code 1) |

## Speed and platforms

Measured on an Apple Silicon Mac with Python 3.12 and Docling 2.159:

- The first scanned page in a process takes about 5 to 7 seconds while the
  models load.
- After that, under a second per page or image (0.3 s for a one-page image,
  0.6 s for two scanned pages).
- A `ragfuse ingest` of a scanned PDF and an image peaked at about 1.9 GB of
  memory, embedding model included.

Docling ships wheels for Python 3.11 to 3.14 on Linux, Windows, and macOS 14 or
later on Apple Silicon.

## What we tested

- Generated invoices (a PNG, a scanned-only PDF, and PDFs that mix typed and
  scanned pages), read word for word and in page order through `ragfuse ingest`
  and `ragfuse ask`.
- The unit tests cover page order, runs of scanned pages, a failed OCR call,
  missing-extra messages and upload checks. The real-engine tests run in CI on
  Linux on every push (`tests/test_ocr.py`, `tests/test_places.py`).
