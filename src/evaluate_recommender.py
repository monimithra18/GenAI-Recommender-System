import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
import ollama

# 1. Setup Data and Retrieval Engine
print("Setting up evaluation pipeline...")
df_ratings = pd.read_csv('data/processed_movie100k.csv')
model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

# 2. Select a test sample of users who have rated multiple movies highly
users_with_many_ratings = df_ratings[df_ratings['rating'] == 5]['user_id'].value_counts()
test_users = users_with_many_ratings[users_with_many_ratings >= 10].index[:5].tolist()

hits = 0
K = 10
print(f"\nEvaluating Hit Ratio@{K} on {len(test_users)} test users...\n")

for user_id in test_users:
    user_data = df_ratings[df_ratings['user_id'] == user_id]
    five_stars = user_data[user_data['rating'] == 5]['movie_title'].tolist()
    
    # Ground Truth: Hold out the latest 5-star movie
    target_movie = five_stars[-1]
    training_history = five_stars[:-1]
    
    # Synthesize taste profile from the remaining history
    prompt = f"A user loves these movies: {', '.join(training_history[:10])}. Summarize their movie taste in one sentence."
    response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
    profile = response['message']['content']
    
    # Retrieve top K candidates using vector similarity
    query_emb = model.encode(profile).tolist()
    results = collection.query(query_embeddings=[query_emb], n_results=K)
    recommended_titles = [results['metadatas'][0][i]['movie_title'] for i in range(len(results['ids'][0]))]
    
    # Check for a Hit
    is_hit = target_movie in recommended_titles
    if is_hit:
        hits += 1
        
    print(f"User {user_id}:")
    print(f"  Target Held-out Movie: '{target_movie}'")
    print(f"  Hit in Top-{K}? {'✅ Yes' if is_hit else '❌ No'}\n")

hit_ratio = hits / len(test_users)
print("================ EVALUATION SUMMARY ================")
print(f"Total Users Evaluated: {len(test_users)}")
print(f"Hit Ratio @ {K}: {hit_ratio * 100:.1f}%")
print("====================================================")