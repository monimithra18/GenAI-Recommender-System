import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
import chromadb
from sentence_transformers import SentenceTransformer
import math

print("Initializing True Hybrid Evaluation Pipeline...")
df_ratings = pd.read_csv('data/processed_movie100k.csv')

# Setup CF
user_item_matrix = df_ratings.pivot_table(index='user_id', columns='movie_title', values='rating').fillna(0)
svd = TruncatedSVD(n_components=20, random_state=42)
user_features = svd.fit_transform(user_item_matrix)
item_features = svd.components_
df_predicted_ratings = pd.DataFrame(np.dot(user_features, item_features), index=user_item_matrix.index, columns=user_item_matrix.columns)

# Setup Semantic Retrieval
model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

def calculate_mrr(rank):
    return 1.0 / rank if rank > 0 else 0.0

def calculate_ndcg(rank, k=10):
    if rank == 0 or rank > k:
        return 0.0
    return (1.0 / math.log2(rank + 1)) / (1.0 / math.log2(1 + 1))

# Let's expand our test size slightly for better statistical significance
test_users = [1, 7, 90, 592, 747, 13, 276, 405, 655, 916]
K = 10
ALPHA = 0.7  # Favor CF since it uses exact user history
mrr_scores, ndcg_scores = [], []

print(f"\nEvaluating MRR and NDCG@{K} on {len(test_users)} users...\n")

for user_id in test_users:
    user_history = df_ratings[df_ratings['user_id'] == user_id]
    five_stars = user_history[user_history['rating'] == 5]['movie_title'].tolist()
    
    if len(five_stars) < 2: continue
        
    target_movie = five_stars[-1]
    history = five_stars[:-1]
    watched = set(user_history['movie_title'].tolist()) - {target_movie}
    
    # 1. GENERATE CANDIDATES FROM CHROMA (Semantic)
    user_taste_query = f"Movies similar to {', '.join(history[:5])}"
    query_emb = model.encode(user_taste_query).tolist()
    semantic_results = collection.query(query_embeddings=[query_emb], n_results=100)
    semantic_candidates = [semantic_results['metadatas'][0][i]['movie_title'] for i in range(len(semantic_results['ids'][0]))]
    
    # 2. GENERATE CANDIDATES FROM SVD (Collaborative)
    cf_candidates = df_predicted_ratings.loc[user_id].sort_values(ascending=False).head(100).index.tolist()
    
    # 3. UNION THE CANDIDATE POOLS (The Fix!)
    master_candidates = set(semantic_candidates + cf_candidates) - watched
    
    candidate_data = []
    for title in master_candidates:
        if title in df_predicted_ratings.columns:
            # Get CF Score
            cf_score = df_predicted_ratings.loc[user_id, title]
            
            # Get Semantic Score (Assign a default low score if it wasn't in the top Chroma results)
            if title in semantic_candidates:
                idx = semantic_candidates.index(title)
                dist = semantic_results['distances'][0][idx]
                sem_score = 1.0 - (dist / 2.0)
            else:
                sem_score = 0.1 
                
            candidate_data.append({'title': title, 'sem': sem_score, 'cf': cf_score})
            
    if not candidate_data: continue
        
    df_c = pd.DataFrame(candidate_data)
    df_c['norm_sem'] = (df_c['sem'] - df_c['sem'].min()) / (df_c['sem'].max() - df_c['sem'].min() + 1e-9)
    df_c['norm_cf'] = (df_c['cf'] - df_c['cf'].min()) / (df_c['cf'].max() - df_c['cf'].min() + 1e-9)
    
    # Calculate Final Hybrid Score
    df_c['score'] = (ALPHA * df_c['norm_cf']) + ((1 - ALPHA) * df_c['norm_sem'])
    
    top_k = df_c.sort_values(by='score', ascending=False).head(K)['title'].tolist()
    
    rank = top_k.index(target_movie) + 1 if target_movie in top_k else 0
    mrr_scores.append(calculate_mrr(rank))
    ndcg_scores.append(calculate_ndcg(rank, K))

print("================ EVALUATION RESULTS ================")
print(f"Mean Reciprocal Rank (MRR): {np.mean(mrr_scores):.4f}")
print(f"Average NDCG@{K}: {np.mean(ndcg_scores):.4f}")
print("====================================================")