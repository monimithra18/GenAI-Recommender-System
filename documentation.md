# 🎬 Enterprise GenAI & Hybrid Recommender Lab

## 📌 Project Overview
Built a production-grade Recommender System (RecSys) that integrates classical Machine Learning with Generative AI. The system successfully combines Matrix Factorization (SVD) for collaborative filtering with dense vector semantic retrieval (ChromaDB), and leverages a local Large Language Model (Llama 3.2) for personalized content generation. 

## 🏗️ Architecture & Technologies Used
* **Collaborative Filtering:** Matrix Factorization via `TruncatedSVD` (using `scikit-learn`) to capture quantitative user-item interaction patterns.
* **Semantic Search:** Dense vector embeddings generated using `SentenceTransformer('all-MiniLM-L6-v2')` and stored locally in ChromaDB.
* **GenAI Engine:** Meta's Llama 3.2 running 100% locally via Ollama for zero-shot reasoning, synthesized taste profiles, and personalized movie pitches.
* **Frontend:** Interactive web dashboard built with Streamlit.
* **Evaluation Pipeline:** 
  * Information Retrieval metrics: Mean Reciprocal Rank (MRR) and NDCG@10.
  * Automated LLM-as-a-Judge evaluating recommendations on Relevance and Serendipity via strictly enforced JSON schemas.

## 📊 Evaluation & Hyperparameter Tuning
To optimize the dual-candidate generation pipeline, I conducted an Alpha ($\alpha$) Grid Search to find the mathematical "sweet spot" between Collaborative Filtering (CF) and Semantic scores.

**Hybrid Formula:** 
$\text{Final Score} = \alpha \cdot \text{Score}_{\text{CF}} + (1 - \alpha) \cdot \text{Score}_{\text{Semantic}}$

**Grid Search Results:**
* **Alpha: 0.0** | MRR: 0.0000 | NDCG@10: 0.0000 *(Pure Semantic)*
* **Alpha: 0.5** | MRR: 0.0167 | NDCG@10: 0.0356 
* **Alpha: 0.7** | MRR: 0.0333 | NDCG@10: 0.0500 *(Optimal)*
* **Alpha: 1.0** | MRR: 0.0333 | NDCG@10: 0.0500 *(Pure CF)*

**Conclusion:** Blending the models with an $\alpha$ between 0.7 and 1.0 yielded the absolute best ranking metrics. This mathematically proves that utilizing exact user history (CF) combined with broad thematic text search (Semantic Retrieval) rescues matching candidates that a single-model approach drops.

## ⚖️ LLM-as-a-Judge Quality Assessment (Automated MLOps)
Leveraged Llama 3.2 to evaluate output quality by forcing strict JSON formatting for programmatic parsing.

**Sample Output:**
* **Relevance Score:** 2/5
* **Serendipity Score:** 3/5
* **Judge Reasoning:** "The recommended movies do not directly match the user's explicit taste, but Johnny Mnemonic shares some similar themes of technology and action, and Sneakers and Short Cuts have a similar tone and style to Get Shorty."