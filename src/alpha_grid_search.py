import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
import chromadb
from sentence_transformers import SentenceTransformer
import math

print("Initializing Alpha Grid Search...")
df_ratings = pd.read_csv('data/processed_movie100k.csv')

# Setup CF
user_item_matrix = df_ratings.pivot_table(index='user_id', columns='movie_title', values='rating').fillna(0)
svd = TruncatedSVD(n_components=20, random_state=42)
user_features = svd.fit_transform(user_item_matrix)
item_features = svd.components_
df_predicted = pd.DataFrame(np.dot(user_features, item_features), index=user_item_matrix.index, columns=user_item_matrix.columns)

# Setup Semantic
model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

def calculate_ndcg(rank, k=10):
    if rank == 0 or rank > k: return 0.0
    return (1.0 / math.log2(rank + 1)) / (1.0 / math.log2(1 + 1))

# Using our established test users
test_users = [1, 7, 90, 592, 747, 13, 276, 405, 655, 916]
K = 10

print("Testing alphas from 0.0 to 1.0...\n")
results_log = []

# Loop through all possible Alpha combinations
for alpha in np.arange(0.0, 1.1, 0.1):
    alpha = round(alpha, 1)
    mrr_scores, ndcg_scores = [], []
    
    for user_id in test_users:
        user_hist = df_ratings[df_ratings['user_id'] == user_id]
        five_stars = user_hist[user_hist['rating'] == 5]['movie_title'].tolist()
        if len(five_stars) < 2: continue
            
        target = five_stars[-1]
        history = five_stars[:-1]
        watched = set(user_hist['movie_title'].tolist()) - {target}
        
        # 1. Semantic Candidates
        query_emb = model.encode(f"Movies similar to {', '.join(history[:5])}").tolist()
        sem_res = collection.query(query_embeddings=[query_emb], n_results=100)
        sem_cands = [sem_res['metadatas'][0][i]['movie_title'] for i in range(len(sem_res['ids'][0]))]
        
        # 2. CF Candidates
        cf_cands = df_predicted.loc[user_id].sort_values(ascending=False).head(100).index.tolist()
        
        # 3. Master Union
        master_cands = set(sem_cands + cf_cands) - watched
        
        cand_data = []
        for title in master_cands:
            if title in df_predicted.columns:
                cf_score = df_predicted.loc[user_id, title]
                sem_score = 1.0 - (sem_res['distances'][0][sem_cands.index(title)] / 2.0) if title in sem_cands else 0.1
                cand_data.append({'title': title, 'sem': sem_score, 'cf': cf_score})
                
        if not cand_data: continue
            
        df_c = pd.DataFrame(cand_data)
        df_c['norm_sem'] = (df_c['sem'] - df_c['sem'].min()) / (df_c['sem'].max() - df_c['sem'].min() + 1e-9)
        df_c['norm_cf'] = (df_c['cf'] - df_c['cf'].min()) / (df_c['cf'].max() - df_c['cf'].min() + 1e-9)
        
        # Score candidates with the current Alpha
        df_c['score'] = (alpha * df_c['norm_cf']) + ((1 - alpha) * df_c['norm_sem'])
        top_k = df_c.sort_values(by='score', ascending=False).head(K)['title'].tolist()
        
        rank = top_k.index(target) + 1 if target in top_k else 0
        mrr_scores.append(1.0 / rank if rank > 0 else 0.0)
        ndcg_scores.append(calculate_ndcg(rank, K))
        
    avg_mrr = np.mean(mrr_scores)
    avg_ndcg = np.mean(ndcg_scores)
    results_log.append(f"Alpha: {alpha} | MRR: {avg_mrr:.4f} | NDCG@{K}: {avg_ndcg:.4f}")

print("================ GRID SEARCH RESULTS ================")
for log in results_log:
    print(log)
print("=====================================================")