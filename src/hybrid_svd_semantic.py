import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load Data
print("Loading rating interactions and semantic database...")
df_ratings = pd.read_csv('data/processed_movie100k.csv')

# 2. Build User-Item Interaction Matrix for Collaborative Filtering
user_item_matrix = df_ratings.pivot_table(index='user_id', columns='movie_title', values='rating').fillna(0)

# Decompose matrix with TruncatedSVD (Matrix Factorization)
svd = TruncatedSVD(n_components=20, random_state=42)
user_features = svd.fit_transform(user_item_matrix)
item_features = svd.components_

# Reconstruct predicted rating matrix
predicted_ratings_matrix = np.dot(user_features, item_features)
df_predicted_ratings = pd.DataFrame(predicted_ratings_matrix, index=user_item_matrix.index, columns=user_item_matrix.columns)

# 3. Setup Semantic Search
model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

# 4. Target User Evaluation
TARGET_USER = 7
ALPHA = 0.5  # 50% Collaborative Filtering weight, 50% Semantic weight

# Get user history
user_history = df_ratings[df_ratings['user_id'] == TARGET_USER]
watched_movies = set(user_history['movie_title'].tolist())
top_rated = user_history[user_history['rating'] >= 4]['movie_title'].tolist()

print(f"\nUser {TARGET_USER} top rated movies: {top_rated[:3]}")

# Generate a taste query from user's favorite movies
user_taste_query = f"Movies similar to {', '.join(top_rated[:5])}"
query_embedding = model.encode(user_taste_query).tolist()

# Query ChromaDB for top candidates
results = collection.query(query_embeddings=[query_embedding], n_results=100)

candidate_data = []
for i in range(len(results['ids'][0])):
    title = results['metadatas'][0][i]['movie_title']
    distance = results['distances'][0][i]
    
    # Calculate cosine similarity from distance
    semantic_sim = 1.0 - (distance / 2.0)
    
    # Check if candidate exists in CF matrix and is unseen
    if title in df_predicted_ratings.columns and title not in watched_movies:
        cf_score = df_predicted_ratings.loc[TARGET_USER, title]
        candidate_data.append({
            'movie_title': title,
            'semantic_score': semantic_sim,
            'cf_score': cf_score
        })

df_candidates = pd.DataFrame(candidate_data)

# Normalize scores between 0 and 1
df_candidates['norm_semantic'] = (df_candidates['semantic_score'] - df_candidates['semantic_score'].min()) / (df_candidates['semantic_score'].max() - df_candidates['semantic_score'].min() + 1e-9)
df_candidates['norm_cf'] = (df_candidates['cf_score'] - df_candidates['cf_score'].min()) / (df_candidates['cf_score'].max() - df_candidates['cf_score'].min() + 1e-9)

# Calculate Ensemble Hybrid Score
df_candidates['hybrid_score'] = (ALPHA * df_candidates['norm_cf']) + ((1 - ALPHA) * df_candidates['norm_semantic'])
df_top_recommendations = df_candidates.sort_values(by='hybrid_score', ascending=False).head(5)

print("\n================ TOP 5 HYBRID RECOMMENDATIONS ================")
print(df_top_recommendations[['movie_title', 'norm_cf', 'norm_semantic', 'hybrid_score']].to_string(index=False))
print("==============================================================")