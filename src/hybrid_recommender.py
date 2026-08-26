import pandas as pd
import chromadb
import ollama
from sentence_transformers import SentenceTransformer

# 1. Load User History & Setup Pipeline
print("Loading user ratings and retrieval pipeline...")
df_ratings = pd.read_csv('data/processed_movie100k.csv')
model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

# 2. Extract History for a Specific User (e.g., User ID: 1)
TARGET_USER = 1
user_history = df_ratings[df_ratings['user_id'] == TARGET_USER]
top_rated = user_history[user_history['rating'] >= 4]['movie_title'].tolist()
watched_movies = user_history['movie_title'].tolist()

print(f"\nUser {TARGET_USER} has highly rated {len(top_rated)} movies, including: {top_rated[:3]}")

# 3. Use LLM to Synthesize a Preference Profile
profile_prompt = f"A user loves these movies: {', '.join(top_rated[:15])}. Describe their movie taste in one single, concise sentence."

print("\nSynthesizing user preference profile with Llama 3.2...")
profile_response = ollama.chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': profile_prompt}]
)
synthetic_profile = profile_response['message']['content'].replace('"', '')
print(f"Synthesized Profile: {synthetic_profile}")

# 4. Query Vector DB using the Synthetic Profile
query_embedding = model.encode(synthetic_profile).tolist()
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=10 # Fetch more candidates to filter out watched ones
)

# 5. Filter out movies the user has already watched
candidate_movies = []
for i in range(len(results['ids'][0])):
    title = results['metadatas'][0][i]['movie_title']
    summary = results['documents'][0][i]
    if title not in watched_movies:
        candidate_movies.append({'title': title, 'summary': summary})
    if len(candidate_movies) == 3: # Keep top 3 unseen
        break

print("\n--- Top Unseen Recommendations ---")
for idx, movie in enumerate(candidate_movies):
    print(f"{idx+1}. {movie['title']}")