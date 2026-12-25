# lesson = 1 loading a  single document 

from langchain_community.document_loaders import TextLoader
loader = TextLoader("docs/Google.txt",encoding="utf-8")
documents = loader.load()
print(documents)

# =======================================================================================

# pdf loader

from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("docs/Nvidia.pdf")

documents = loader.load()
print("Total_documents :" , len(documents))

for document in documents:
    print("\n page_content",document.page_content)
    print("\n meta_data : ",document.metadata)

# ============================================================================
# docx file loading 

from langchain_community.document_loaders import Docx2txtLoader

loader = Docx2txtLoader(
    "docs/Nvidia.docx"
)

documents = loader.load()

print("total length :",len(documents))

for document in documents:
    print("\n page_content:",document.page_content)
    print("METADATA:",document.metadata)

# ============================================================================
# fro csv loading 
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    "docs/companies.csv"
)

document = loader.load()
print("total_documents:",len(document))

for documents in document:
    print("Page_content:",documents.page_content)
    print("MetaData:",documents.metadata)


# ================================================================================================================================
# this one for xls 

import openpyxl
from langchain_core.documents import Document

workbook = openpyxl.load_workbook(
    "docs/companies_rag_practice.xlsx"
)

sheet = workbook.active

headers = [
    cell.value for cell in sheet[1]
]

documents = []

for row in sheet.iter_rows(min_row=2, values_only=True):

    row_data = dict(zip(headers, row))

    content = "\n".join(
        f"{key}: {value}"
        for key, value in row_data.items()
    )

    document = Document(
        page_content=content,
        metadata={
            "source": "docs/Companies.xlsx",
            "sheet": sheet.title
        }
    )

    documents.append(document)

print("Total Documents:", len(documents))

for doc in documents:
    print("\nPage Content:")
    print(doc.page_content)

    print("Metadata:")
    print(doc.metadata)


# ===========================================================================
# lesson = 2 loading a multiple document 

from langchain_community.document_loaders import DirectoryLoader, TextLoader
loader = DirectoryLoader(
    "docs/",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    show_progress=True
)

documents = loader.load()

print("Total documents:", len(documents))

for document in documents:
    print(document.metadata)
    print(document.page_content[:200])

# =============================================================================================
    
# # lesson = 3: Document Splitting

from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)


# ========================================================================================
# # lesson = 4: Embeddings

from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# =================================================================================================
# # lesson = 5: Vector Database Storage

from langchain_chroma import Chroma

db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="db/chroma_db"
)

# =======================================================================================================
# text splitting into fix size 

from langchain_text_splitters import CharacterTextSplitter

text = """
RAG stands for Retrieval Augmented Generation.
It helps LLMs answer questions using external documents.
Documents are split into smaller chunks before embedding.
These chunks are converted into vectors and stored in a vector database.
"""

splitter = CharacterTextSplitter(
    separator=" ",
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {i}:")
    print(chunk)


# ===========================================================================================================
# recursive chunking 

from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
RAG stands for Retrieval Augmented Generation.

It helps LLMs answer questions using external documents.
Documents are split into smaller chunks before embedding.

These chunks are converted into vectors.
Vectors are stored inside a vector database.
"""

splitters = RecursiveCharacterTextSplitter(
    chunk_size = 100 ,
    chunk_overlap = 20 
)

chunks = splitters.split_text(text)

print("Total_len_chunks :",len(chunks))

for i,chunk in enumerate(chunks,start=1):
    print(f"\n chunk{i}")
    print(chunk)

# ============================================================================================================
 # semantic analysis 

from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

splitter = SemanticChunker(
    embeddings=embedding_model,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=50
)

text = """
Artificial Intelligence helps machines perform intelligent tasks.
Machine Learning is a subset of Artificial Intelligence.
Deep Learning uses neural networks for learning.

PostgreSQL is a relational database.
MongoDB is a NoSQL database.
Databases store and manage information.

"""

chunks = splitter.split_text(text)

# Remove empty chunks
chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {i}:")
    print(chunk)


#  =====================================================================================================
 # text ko split karna in particualr size me 

from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
RAG stands for Retrieval Augmented Generation.
It helps LLMs answer questions using external documents.

Documents are split into smaller chunks before embedding.
These chunks are converted into vectors.

Vectors are stored inside a vector database.
The retriever finds relevant chunks for user questions.
"""

sizes = [50, 100, 200]

for size in sizes:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=10
    )

    chunks = splitter.split_text(text)

    print(f"\nChunk Size: {size}")
    print("Total Chunks:", len(chunks))

# ======================================================================================
# Metadata kya hota hai?

from langchain_core.documents import Document


doc = Document(
    page_content="NVIDIA develops GPUs and AI technologies.",

    metadata={
        "source": "Nvidia.pdf",
        "page": 1,
        "company": "NVIDIA",
        "category": "Technology"
    }
)


print("Content:")
print(doc.page_content)

print("\nMetadata:")
print(doc.metadata)

print("\nSource:", doc.metadata["source"])
print("Company:", doc.metadata["company"])
print("Category:", doc.metadata["category"])


# =========================================================================

# metadata cleaning 

from langchain_core.documents import Document

documents = [
    Document(
        page_content="NVIDIA develops GPUs.",
        metadata={
            "company": " NVIDIA ",
            "category": " Technology ",
            "source": " Nvidia.pdf "
        }
    ),
    Document(
        page_content="Google develops search technology.",
        metadata={
            "company": " Google ",
            "category": None,
            "source": " Google.pdf "
        }
    )
]

for doc in documents:

    for key, value in doc.metadata.items():

        if isinstance(value, str):
            doc.metadata[key] = value.strip()

        if value is None:
            doc.metadata[key] = "Unknown"


for i, doc in enumerate(documents, start=1):

    print(f"\nDocument {i}")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)


# =====================================================================================

# Chapter 13: Duplicate Detection

from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader
)

DOCS_DIRECTORY = Path("docs")

documents = []

for file_path in DOCS_DIRECTORY.glob("*.txt"):

    loader = TextLoader(
        str(file_path),
        encoding="utf-8"
    )

    documents.extend(loader.load())


for file_path in DOCS_DIRECTORY.glob("*.pdf"):

    loader = PyPDFLoader(str(file_path))

    documents.extend(loader.load())


for file_path in DOCS_DIRECTORY.glob("*.docx"):

    loader = Docx2txtLoader(str(file_path))

    documents.extend(loader.load())


print("Total Documents Loaded:", len(documents))

for doc in documents:

    print("\nContent:", doc.page_content[:100])
    print("Metadata:", doc.metadata)


# ==============================================================================================

# incremental 


from pathlib import Path
import json

DOCS_DIRECTORY = Path("docs")
TRACKING_FILE = Path("processed_files.json")


if TRACKING_FILE.exists():

    with open(TRACKING_FILE, "r", encoding="utf-8") as file:
        processed_files = json.load(file)

else:
    processed_files = []


all_files = []

for extension in ["*.txt", "*.pdf", "*.docx", "*.csv", "*.xlsx"]:
    all_files.extend(DOCS_DIRECTORY.glob(extension))


new_files = []

for file_path in all_files:

    file_name = str(file_path)

    if file_name not in processed_files:
        new_files.append(file_name)


print("Total Files:", len(all_files))
print("Already Processed:", len(processed_files))
print("New Files:", len(new_files))

for file in new_files:
    print("New File:", file)


processed_files.extend(new_files)

with open(TRACKING_FILE, "w", encoding="utf-8") as file:
    json.dump(processed_files, file, indent=4)

print("\nJSON Tracking Updated Successfully!")


#  =====================================================================================
  # document update and delete 


from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory="db/chroma_db",
    embedding_function=embedding_model
)

document = Document(
    page_content="NVIDIA develops GPUs and AI technologies.",
    metadata={
        "company": "NVIDIA",
        "source": "Nvidia.txt"
    }
)

document_id = "nvidia_test_001"

db.add_documents(
    documents=[document],
    ids=[document_id]
)

print("Document Added!")

updated_document = Document(
    page_content="NVIDIA develops advanced GPUs and AI chips.",
    metadata={
        "company": "NVIDIA",
        "source": "Nvidia.txt"
    }
)

db.update_documents(
    ids=[document_id],
    documents=[updated_document]
)

print("Document Updated!")

db.delete(ids=[document_id])

print("Document Deleted!")


 # ================================================================================================


from langchain_core.documents import Document

documents = []

for i in range(1, 11):

    doc = Document(
        page_content=f"This is document number {i}",
        metadata={"document_id": i}
    )

    documents.append(doc)


BATCH_SIZE = 3

for i in range(0, len(documents), BATCH_SIZE):

    batch = documents[i:i + BATCH_SIZE]

    print(f"\nProcessing Batch {(i // BATCH_SIZE) + 1}")

    for doc in batch:
        print(doc.page_content)

    print("Batch Size:", len(batch))


 # ==============================================================================================


from pathlib import Path
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)

DOCS_DIRECTORY = Path("docs")

documents = []
failed_files = []

all_files = list(DOCS_DIRECTORY.glob("*.txt"))
all_files += list(DOCS_DIRECTORY.glob("*.pdf"))

for file_path in all_files:

    try:

        if file_path.suffix.lower() == ".txt":

            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

        elif file_path.suffix.lower() == ".pdf":

            loader = PyPDFLoader(str(file_path))

        loaded_documents = loader.load()

        documents.extend(loaded_documents)

        print("Successfully Loaded:", file_path.name)

    except Exception as e:

        failed_files.append(file_path.name)

        print("Failed:", file_path.name)
        print("Error:", e)



print("\n===== INGESTION REPORT =====")

print("Total Loaded Documents:", len(documents))
print("Failed Files:", len(failed_files))

for file in failed_files:
    print(file)


# ===========================================================================================


from pdf2image import convert_from_path
import pytesseract

# Step 1: Tesseract executable path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

pdf_path = "docs/scanned.pdf"

# Step 3: Convert PDF pages into images
pages = convert_from_path(
    pdf_path,
    poppler_path=r"C:\poppler\Library\bin"
)

for page_number, image in enumerate(pages, start=1):

    text = pytesseract.image_to_string(image)

    print(f"\nPage {page_number}")
    print(text)

# =================================================================================
 