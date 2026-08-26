import chromadb
from sentence_transformers import SentenceTransformer

print("Loading local embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

print("Connecting to local ChromaDB...")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

# Let's simulate a user looking for a specific type of movie
query_text = "A thrilling science fiction movie about space travel, aliens, and artificial intelligence."

print(f"\nSearching for movies matching: '{query_text}'")
query_embedding = model.encode(query_text).tolist()

# Query the database
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3 # Fetch top 3 closest matches
)

print("\n--- Top 3 Movie Recommendations ---")
for i in range(len(results['ids'][0])):
    title = results['metadatas'][0][i]['movie_title']
    distance = results['distances'][0][i]
    # Truncate summary for easy reading
    summary = results['documents'][0][i][:150] + "..." 
    print(f"{i+1}. {title} (Distance: {distance:.4f})")
    print(f"   Summary: {summary}\n")