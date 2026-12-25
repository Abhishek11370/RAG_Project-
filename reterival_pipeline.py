
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder


# Step 1: Configuration

PERSIST_DIRECTORY = "db/chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# Step 2: Initialize embedding model

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# Step 3: Load existing vector database

db = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embedding_model
)


# Step 4: Load reranker model

reranker = CrossEncoder(RERANKER_MODEL)


# Step 5: Take user question

query = input("Enter your question: ")


# Step 6: Query Expansion

expanded_queries = [
    query,
    "What was NVIDIA's first graphics accelerator?",
    "Which was NVIDIA's earliest graphics chip?"
]


# Step 7: Retrieve candidate documents

all_results = []

for expand_query in expanded_queries:

    print("\nSearching:", expand_query)

    results = db.similarity_search_with_score(
        expand_query,
        k=5
    )

    all_results.extend(results)


# Step 8: Remove duplicate chunks

unique_results = []
seen_chunks = set()

for doc, distance in all_results:

    if doc.page_content not in seen_chunks:

        seen_chunks.add(doc.page_content)

        unique_results.append((doc, distance))


print("\nTotal retrieved:", len(all_results))
print("Unique results:", len(unique_results))


# Step 9: Prepare question-document pairs

pairs = []

for doc, distance in unique_results:

    pairs.append([
        query,
        doc.page_content
    ])


# Step 10: Calculate reranking scores

scores = reranker.predict(pairs)


# Step 11: Sort documents by reranking score

ranked_results = sorted(
    zip(unique_results, scores),
    key=lambda x: float(x[1]),
    reverse=True
)


# Step 12: Display top 3 reranked results

print("\n=== FINAL RERANKED RESULTS ===")

for i, ((doc, distance), rerank_score) in enumerate(
    ranked_results[:3],
    start=1
):

    print(f"\nResult {i}:")
    print("Content:", doc.page_content)
    print("Source:", doc.metadata)
    print("Chroma Distance:", distance)
    print("Reranking Score:", float(rerank_score))


# Synthetic Questions: 

# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"