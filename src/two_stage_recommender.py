import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
import ollama

print("Loading Two-Stage Pipeline...")
df_ratings = pd.read_csv('data/processed_movie100k.csv')
model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

# Let's test this on User 7 (who failed the basic test earlier)
TARGET_USER = 7 
user_data = df_ratings[df_ratings['user_id'] == TARGET_USER]
five_stars = user_data[user_data['rating'] == 5]['movie_title'].tolist()

# Hide the last movie as our target
history = five_stars[:-1] 
target_movie = five_stars[-1] 

print(f"\nUser {TARGET_USER} loved: {history[:3]}...")

# --- STAGE 1: Broad Retrieval (Top 50) ---
profile_prompt = f"Summarize taste for a user who likes: {', '.join(history[:10])}"
profile = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': profile_prompt}])['message']['content']

query_emb = model.encode(profile).tolist()
results = collection.query(query_embeddings=[query_emb], n_results=50)

# Filter out movies they already watched
candidates = [title for title in results['metadatas'][0] if title['movie_title'] not in history]
candidate_titles = [c['movie_title'] for c in candidates]
print(f"\nStage 1 retrieved {len(candidate_titles)} broad candidates.")

# --- STAGE 2: LLM Re-Ranking ---
rerank_prompt = f"""
A user's favorite movies include: {', '.join(history[:10])}

Here are {len(candidate_titles)} candidate movies:
{', '.join(candidate_titles)}

Pick exactly the top 5 movies from these candidates that the user is most likely to rate 5 stars. 
Only output the 5 movie titles, one per line. Do not include any other text.
"""

print("\nStage 2: Llama 3.2 is re-ranking the candidates based on deep patterns...")
rerank_response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': rerank_prompt}])

print("\n================ FINAL TOP 5 ================")
print(rerank_response['message']['content'])
print("=============================================")
print(f"Target we are hoping to see: '{target_movie}'")