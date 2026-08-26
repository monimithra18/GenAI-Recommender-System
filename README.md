Markdown
# 🎬 Hybrid Enterprise GenAI Recommender System

A full-stack, enterprise-grade movie recommendation platform combining classical **Collaborative Filtering (Matrix Factorization via SVD)**, **Dense Vector Retrieval (ChromaDB + Sentence Transformers)**, **Local LLM Reasoning & Pitch Generation (Llama 3.2 via Ollama)**, and **Automated MLOps Quality Assessment (LLM-as-a-Judge)**.

---

## 📌 Problem Statement

Traditional recommendation systems face distinct trade-offs:

1. **Collaborative Filtering (CF)** relies strictly on historical user-item interactions. While accurate for known behavior, it fails to understand item contents and plot information, creating challenges with cold-start scenarios and limiting explainability.

2. **Pure Semantic Search (Content-Based RAG)** retrieves items based solely on text descriptions or plot similarity. It understands content but ignores latent collaborative user behavior patterns, which can lead to redundant or less personalized recommendations.

3. **Black-Box AI Recommendations** can lack interpretability, conversational reasoning, and rigorous ranking-metric validation.

### 💡 The Solution

This project introduces a **True Hybrid Multi-Stage Architecture**:

* **Multi-Source Candidate Generation:** Retrieves candidates simultaneously from collaborative interaction spaces and dense semantic plot vectors.
* **Ensemble Hybrid Scoring:** Blends mathematical user-item latent ratings with semantic similarity scores using an optimized hyperparameter $\alpha$.
* **LLM Re-Ranking & Explanation:** Synthesizes user taste profiles and generates personalized recommendation pitches using a local LLM.
* **Automated MLOps Judge:** Uses structured JSON schema enforcement to evaluate recommendation relevance and serendipity.

---

## 🛠️ Tools & Technologies

| Category         | Technology                                   | Purpose                                                       |
| ---------------- | -------------------------------------------- | ------------------------------------------------------------- |
| Language         | Python 3.10+                                 | Core programming language                                     |
| Machine Learning | `scikit-learn` (`TruncatedSVD`)              | Latent matrix factorization for collaborative filtering       |
| Vector Database  | `ChromaDB`                                   | Local persistent dense vector storage and query engine        |
| Embeddings       | `sentence-transformers` (`all-MiniLM-L6-v2`) | Plot and taste-profile vectorization                          |
| Generative AI    | Meta `Llama 3.2` via `Ollama`                | Local LLM for profiling, pitch generation, and LLM-as-a-Judge |
| Data Processing  | `pandas`, `numpy`                            | Data manipulation and numerical operations                    |
| Web Dashboard    | `Streamlit`                                  | Interactive recommendation interface                          |

---

## 📐 Mathematical Formulations

### 1. Matrix Factorization — Truncated SVD

The user-item rating matrix:
$$R \in \mathbb{R}^{m \times n}$$

is factorized into lower-rank matrices:
$$R \approx U\Sigma V^T$$

Where:
* $U \in \mathbb{R}^{m \times k}$ represents latent user features.
* $\Sigma \in \mathbb{R}^{k \times k}$ contains singular values.
* $V^T \in \mathbb{R}^{k \times n}$ represents latent item features.

The reconstructed rating prediction is:
$$\hat{R} = U\Sigma V^T$$

---

### 2. Semantic Similarity Score

The semantic score is derived from the cosine distance returned by ChromaDB:
$$\text{Score}_{Semantic} = 1.0 - \left( \frac{d_{cosine}}{2.0} \right)$$

This converts the distance into a similarity-oriented score suitable for downstream ranking.

---

### 3. Min-Max Score Normalization

Because collaborative-filtering and semantic-retrieval scores exist on different numerical scales, both are normalized before combination:
$$\text{Norm}(S) = \frac{S-\min(S)}{\max(S)-\min(S)+\epsilon}$$

where:
$$\epsilon = 10^{-9}$$

prevents division by zero.

---

### 4. Hybrid Ensemble Scoring

The final hybrid score is calculated as:
$$\text{Score}_{Hybrid} = \alpha \cdot \text{Norm}(\text{Score}_{CF}) + (1-\alpha) \cdot \text{Norm}(\text{Score}_{Semantic})$$

The $\alpha$ parameter controls the contribution of collaborative and semantic signals:

| $\alpha$ | Behavior |
| ---: | --- |
| `1.0` | Pure Collaborative Filtering |
| `0.0` | Pure Semantic Search |
| `0 < \alpha < 1` | Hybrid Collaborative + Semantic Ranking |

---

## 📊 Ranking Evaluation Metrics

### Mean Reciprocal Rank (MRR)

MRR measures how highly the first relevant target item appears in the recommendation list:
$$\text{MRR} = \frac{1}{\vert{}U\vert{}} \sum_{u=1}^{\vert{}U\vert{}} \frac{1}{\text{rank}_u}$$

If the target item does not appear within the evaluated top-$K$ results, its reciprocal-rank contribution is `0`.

---

### Normalized Discounted Cumulative Gain (NDCG@K)

NDCG rewards relevant items appearing near the top of the recommendation list:
$$\text{DCG}_K = \sum_{i=1}^{K} \frac{rel_i}{\log_2(i+1)}$$

and:
$$\text{NDCG}_K = \frac{\text{DCG}_K}{\text{IDCG}_K}$$

For binary leave-one-out evaluation with a single relevant target item:
$$\text{IDCG}_K = \frac{1}{\log_2(1+1)} = 1.0$$

---

## 📂 Project Structure

```text
GenAI-Recommender-System/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── movie_wiki.csv
│   └── processed_movie100k.csv
│
├── chroma_db/
│
├── notebooks/
│   ├── prepare_data.ipynb
│   ├── test_train_split.ipynb
│   └── comparing_prompts.ipynb
│
└── src/
    ├── build_vector_db.py
    ├── test_retrieval.py
    ├── rag_recommender.py
    ├── hybrid_recommender.py
    ├── hybrid_svd_semantic.py
    ├── two_stage_recommender.py
    ├── evaluate_recommender.py
    ├── evaluate_metrics.py
    ├── alpha_grid_search.py
    ├── llm_judge.py
    │
    └── archived/
📄 File-by-File Breakdown
Core Frontend
app.py
Provides the complete Streamlit interface with four primary tabs:
Hybrid User Recommender
User-profile selector
Interactive α slider
Candidate-generation score breakdown
Personalized Llama 3.2 recommendation pitches
Freeform Semantic RAG
Natural-language preference input
Direct semantic retrieval against the vector database
LLM-as-a-Judge
Automated recommendation evaluation
Structured JSON output
Relevance and serendipity scoring
Benchmarks & Tuning
α grid-search visualization
Ranking evaluation metrics
Model-performance analysis
Production Pipeline
build_vector_db.py
Reads movie plot data, generates embeddings using all-MiniLM-L6-v2, and stores the resulting vectors and metadata in the persistent ChromaDB database.
test_retrieval.py
Performs sanity checks against the vector database to verify semantic retrieval behavior.
rag_recommender.py
Implements a natural-language RAG recommendation workflow:
Accepts a user preference description.
Queries the vector database.
Retrieves relevant movie plots.
Injects retrieved context into an LLM prompt.
Uses Llama 3.2 to generate a recommendation response.
hybrid_recommender.py
Provides an interaction-driven semantic recommendation approach combining user behavior with semantic retrieval.
hybrid_svd_semantic.py
Implements the core hybrid recommendation engine:
Builds the user-item interaction matrix.
Applies Truncated SVD.
Generates collaborative-filtering scores.
Retrieves semantic candidates from ChromaDB.
Normalizes both scoring systems.
Computes the final hybrid score.
Produces ranked recommendations.
two_stage_recommender.py
Implements a multi-stage recommendation architecture:
Stage 1 — Candidate Generation
Retrieves a larger candidate pool using collaborative and semantic signals.
Stage 2 — LLM Re-Ranking
Provides the candidate set and user history to Llama 3.2 for contextual re-ranking and explanation.
evaluate_recommender.py
Runs a binary hit-ratio-style leave-one-out evaluation to measure whether held-out target items appear in the recommendation set.
evaluate_metrics.py
Evaluates the ranking system using:
MRR
NDCG@10
The evaluation uses leave-one-out testing with multi-source candidate retrieval.
alpha_grid_search.py
Evaluates different collaborative-filtering and semantic-weight combinations by testing:
Plaintext
α ∈ {0.0, 0.1, 0.2, ..., 1.0}
This identifies how ranking performance changes as the relative contribution of collaborative and semantic signals changes.
llm_judge.py
Uses Llama 3.2 with structured JSON output to automatically assess recommendation quality using:
relevance_score
serendipity_score
reasoning
This provides an automated qualitative evaluation layer on top of traditional ranking metrics.
🏗️ Recommendation Pipeline
The complete system follows a multi-stage architecture:
Plaintext
                    ┌──────────────────────┐
                    │   User Interaction   │
                    │       History        │
                    └──────────┬───────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
        ┌─────────────────┐        ┌──────────────────┐
        │ Collaborative   │        │ Semantic Retrieval│
        │ Filtering       │        │                  │
        │                 │        │ Sentence         │
        │ Truncated SVD   │        │ Transformers     │
        └────────┬────────┘        └─────────┬────────┘
                 │                           │
                 │                           │
                 └─────────────┬─────────────┘
                               ▼
                    ┌──────────────────────┐
                    │ Candidate Generation │
                    │ & Score Normalization│
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  Hybrid Ensemble     │
                    │      Scoring         │
                    │                      │
                    │ α·CF + (1-α)·Semantic│
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Top-K Candidates   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Llama 3.2 LLM      │
                    │ Re-Ranking & Pitch   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Personalized Movie   │
                    │ Recommendations      │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   LLM-as-a-Judge     │
                    │ Quality Assessment   │
                    └──────────────────────┘
📊 Experimental Results
1. Alpha (α) Hyperparameter Grid Search
The following experiment evaluates how the balance between collaborative filtering and semantic retrieval affects ranking performance.
α	Collaborative Weight	Semantic Weight	MRR	NDCG@10	Interpretation
0.0	0%	100%	0.0000	0.0000	Pure semantic retrieval
0.1	10%	90%	0.0000	0.0000	Limited collaborative signal
0.2	20%	80%	0.0000	0.0000	Limited collaborative signal
0.3	30%	70%	0.0100	0.0289	Target items begin surfacing
0.4	40%	60%	0.0143	0.0333	Ranking improvement
0.5	50%	50%	0.0167	0.0356	Balanced hybrid baseline
0.6	60%	40%	0.0250	0.0431	Stronger collaborative signal
0.7	70%	30%	0.0333	0.0500	Strong-performing hybrid configuration
0.8	80%	20%	0.0333	0.0500	Same measured performance
0.9	90%	10%	0.0333	0.0500	Same measured performance
1.0	100%	0%	0.0333	0.0500	Pure CF baseline
Key Finding
The experiment shows that the evaluated benchmark is increasingly driven by collaborative signals as α increases. Performance reaches the observed maximum at α=0.7 and remains unchanged through the pure-CF configuration.
This result demonstrates the importance of validating hybrid weights empirically rather than assuming that adding semantic retrieval automatically improves ranking accuracy.
🤖 LLM-as-a-Judge
The system also evaluates recommendations using Llama 3.2 with structured JSON output.
Example Assessment
JSON
{
  "relevance_score": 2,
  "serendipity_score": 3,
  "reasoning": "The recommended movies do not directly match the user's explicit taste, but Johnny Mnemonic shares similar themes of technology and action, and Sneakers and Short Cuts have a similar tone and style to Get Shorty."
}
The structured output allows the evaluation pipeline to programmatically capture both quantitative scores and qualitative reasoning.
🚀 How to Run
1. Clone the Repository
Bash
git clone [https://github.com/YOUR-USERNAME/GenAI-Recommender-System.git](https://github.com/YOUR-USERNAME/GenAI-Recommender-System.git)
cd GenAI-Recommender-System
2. Create a Virtual Environment
Bash
python3 -m venv venv
source venv/bin/activate
3. Install Dependencies
Bash
pip install -r requirements.txt
4. Set Up Ollama
Install and run Ollama locally, then pull the Llama 3.2 model:
Bash
ollama run llama3.2
The local model is used for:
User taste profiling
Recommendation explanations
Candidate re-ranking
LLM-as-a-Judge evaluation
5. Build the ChromaDB Vector Store
Generate embeddings for the movie plot summaries:
Bash
python3 src/build_vector_db.py
This step only needs to be performed when the vector database needs to be created or rebuilt.
6. Run Recommendation Evaluation
Evaluate MRR and NDCG@10:
Bash
python3 src/evaluate_metrics.py
Run the α hyperparameter grid search:
Bash
python3 src/alpha_grid_search.py
Run the automated LLM quality assessment:
Bash
python3 src/llm_judge.py
7. Launch the Streamlit Application
Bash
streamlit run app.py
Then open the Streamlit application in your browser at:
Plaintext
http://localhost:8501
🎯 Project Highlights
This project demonstrates practical experience with:
Collaborative Filtering
Matrix Factorization
Truncated SVD
Dense Vector Retrieval
Sentence Transformers
ChromaDB
Retrieval-Augmented Generation
Local LLM inference
LLM-based re-ranking
Hybrid recommendation systems
Information Retrieval evaluation
MRR and NDCG
Hyperparameter optimization
LLM-as-a-Judge evaluation
Structured JSON generation
Streamlit application development
MLOps-oriented quality assessment
The architecture combines classical recommender-system algorithms, modern vector retrieval, generative AI, and quantitative evaluation into a single end-to-end recommendation platform.| **Vector Database**  | `ChromaDB`                                   | Local persistent dense vector storage and query engine        |
| **Embeddings**       | `sentence-transformers` (`all-MiniLM-L6-v2`) | Plot and taste-profile vectorization                          |
| **Generative AI**    | Meta `Llama 3.2` via `Ollama`                | Local LLM for profiling, pitch generation, and LLM-as-a-Judge |
| **Data Processing**  | `pandas`, `numpy`                            | Data manipulation and numerical operations                    |
| **Web Dashboard**    | `Streamlit`                                  | Interactive recommendation interface                          |

---

## 📐 Mathematical Formulations

### 1. Matrix Factorization — Truncated SVD

The user-item rating matrix is represented as:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?R%20%5Cin%20%5Cmathbb%7BR%7D%5E%7Bm%20%5Ctimes%20n%7D" alt="R is an m by n matrix">
</p>

and factorized into lower-rank matrices:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?R%20%5Capprox%20U%5CSigma%20V%5ET" alt="R approximately equals U Sigma V transpose">
</p>

Where:

* `U ∈ ℝ^(m × k)` represents latent user features.
* `Σ ∈ ℝ^(k × k)` contains singular values.
* `Vᵀ ∈ ℝ^(k × n)` represents latent item features.
* The reconstructed rating prediction is:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Chat%7BR%7D%20%3D%20U%5CSigma%20V%5ET" alt="R hat equals U Sigma V transpose">
</p>

---

### 2. Semantic Similarity Score

The semantic score is derived from the cosine distance returned by ChromaDB:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Ctext%7BScore%7D_%7BSemantic%7D%20%3D%201.0%20-%20%5Cleft%28%20%5Cfrac%7Bd_%7Bcosine%7D%7D%7B2.0%7D%20%5Cright%29" alt="Semantic similarity score formula">
</p>

This converts the distance into a similarity-oriented score suitable for downstream ranking.

---

### 3. Min-Max Score Normalization

Because collaborative-filtering and semantic-retrieval scores exist on different numerical scales, both are normalized before combination:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Ctext%7BNorm%7D%28S%29%20%3D%20%5Cfrac%7BS%20-%20%5Cmin%28S%29%7D%7B%5Cmax%28S%29%20-%20%5Cmin%28S%29%20%2B%20%5Cepsilon%7D" alt="Min max normalization formula">
</p>

where:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Cepsilon%20%3D%2010%5E%7B-9%7D" alt="epsilon equals ten to the negative ninth">
</p>

prevents division by zero.

---

### 4. Hybrid Ensemble Scoring

The final hybrid score is calculated as:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Ctext%7BScore%7D_%7BHybrid%7D%20%3D%20%5Calpha%20%5Ccdot%20%5Ctext%7BNorm%7D%28%5Ctext%7BScore%7D_%7BCF%7D%29%20%2B%20%281-%5Calpha%29%20%5Ccdot%20%5Ctext%7BNorm%7D%28%5Ctext%7BScore%7D_%7BSemantic%7D%29" alt="Hybrid ensemble scoring formula">
</p>

The `α` parameter controls the contribution of collaborative and semantic signals:

|           α | Behavior                                |
| ----------: | --------------------------------------- |
|       `1.0` | Pure Collaborative Filtering            |
|       `0.0` | Pure Semantic Search                    |
| `0 < α < 1` | Hybrid Collaborative + Semantic Ranking |

---

## 📊 Ranking Evaluation Metrics

### Mean Reciprocal Rank (MRR)

MRR measures how highly the first relevant target item appears in the recommendation list:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Ctext%7BMRR%7D%20%3D%20%5Cfrac%7B1%7D%7B%7CU%7C%7D%20%5Csum_%7Bu%3D1%7D%5E%7B%7CU%7D%20%5Cfrac%7B1%7D%7B%5Ctext%7Brank%7D_u%7D" alt="Mean Reciprocal Rank formula">
</p>

If the target item does not appear within the evaluated top-`K` results, its reciprocal-rank contribution is `0`.

---

### Normalized Discounted Cumulative Gain (NDCG@K)

NDCG rewards relevant items appearing near the top of the recommendation list.

The Discounted Cumulative Gain is:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Ctext%7BDCG%7D_K%20%3D%20%5Csum_%7Bi%3D1%7D%5EK%20%5Cfrac%7Brel_i%7D%7B%5Clog_2%28i%2B1%29%7D" alt="DCG at K formula">
</p>

and:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Ctext%7BNDCG%7D_K%20%3D%20%5Cfrac%7B%5Ctext%7BDCG%7D_K%7D%7B%5Ctext%7BIDCG%7D_K%7D" alt="NDCG at K formula">
</p>

For binary leave-one-out evaluation with a single relevant target item:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?%5Ctext%7BIDCG%7D_K%20%3D%20%5Cfrac%7B1%7D%7B%5Clog_2%281%2B1%29%7D%20%3D%201.0" alt="Ideal DCG formula">
</p>

---

## 📂 Project Structure

```text
GenAI-Recommender-System/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── movie_wiki.csv
│   └── processed_movie100k.csv
│
├── chroma_db/
│
├── notebooks/
│   ├── prepare_data.ipynb
│   ├── test_train_split.ipynb
│   └── comparing_prompts.ipynb
│
└── src/
    ├── build_vector_db.py
    ├── test_retrieval.py
    ├── rag_recommender.py
    ├── hybrid_recommender.py
    ├── hybrid_svd_semantic.py
    ├── two_stage_recommender.py
    ├── evaluate_recommender.py
    ├── evaluate_metrics.py
    ├── alpha_grid_search.py
    ├── llm_judge.py
    │
    └── archived/
```

---

## 📄 File-by-File Breakdown

### Core Frontend

#### `app.py`

Provides the complete Streamlit interface with four primary tabs:

1. **Hybrid User Recommender**

   * User-profile selector
   * Interactive `α` slider
   * Candidate-generation score breakdown
   * Personalized Llama 3.2 recommendation pitches

2. **Freeform Semantic RAG**

   * Natural-language preference input
   * Direct semantic retrieval against the vector database

3. **LLM-as-a-Judge**

   * Automated recommendation evaluation
   * Structured JSON output
   * Relevance and serendipity scoring

4. **Benchmarks & Tuning**

   * `α` grid-search visualization
   * Ranking evaluation metrics
   * Model-performance analysis

---

### Production Pipeline

#### `build_vector_db.py`

Reads movie plot data, generates embeddings using `all-MiniLM-L6-v2`, and stores the resulting vectors and metadata in the persistent ChromaDB database.

#### `test_retrieval.py`

Performs sanity checks against the vector database to verify semantic retrieval behavior.

#### `rag_recommender.py`

Implements a natural-language RAG recommendation workflow:

1. Accepts a user preference description.
2. Queries the vector database.
3. Retrieves relevant movie plots.
4. Injects retrieved context into an LLM prompt.
5. Uses Llama 3.2 to generate a recommendation response.

#### `hybrid_recommender.py`

Provides an interaction-driven semantic recommendation approach combining user behavior with semantic retrieval.

#### `hybrid_svd_semantic.py`

Implements the core hybrid recommendation engine:

1. Builds the user-item interaction matrix.
2. Applies Truncated SVD.
3. Generates collaborative-filtering scores.
4. Retrieves semantic candidates from ChromaDB.
5. Normalizes both scoring systems.
6. Computes the final hybrid score.
7. Produces ranked recommendations.

#### `two_stage_recommender.py`

Implements a multi-stage recommendation architecture.

**Stage 1 — Candidate Generation**

Retrieves a larger candidate pool using collaborative and semantic signals.

**Stage 2 — LLM Re-Ranking**

Provides the candidate set and user history to Llama 3.2 for contextual re-ranking and explanation.

#### `evaluate_recommender.py`

Runs a binary hit-ratio-style leave-one-out evaluation to measure whether held-out target items appear in the recommendation set.

#### `evaluate_metrics.py`

Evaluates the ranking system using:

* MRR
* NDCG@10

The evaluation uses leave-one-out testing with multi-source candidate retrieval.

#### `alpha_grid_search.py`

Evaluates different collaborative-filtering and semantic-weight combinations by testing:

```text
α ∈ {0.0, 0.1, 0.2, ..., 1.0}
```

This identifies how ranking performance changes as the relative contribution of collaborative and semantic signals changes.

#### `llm_judge.py`

Uses Llama 3.2 with structured JSON output to automatically assess recommendation quality using:

* `relevance_score`
* `serendipity_score`
* `reasoning`

This provides an automated qualitative evaluation layer on top of traditional ranking metrics.

---

## 🏗️ Recommendation Pipeline

The complete system follows a multi-stage architecture:

```text
                    ┌──────────────────────┐
                    │   User Interaction   │
                    │       History        │
                    └──────────┬───────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
        ┌─────────────────┐        ┌──────────────────┐
        │ Collaborative   │        │ Semantic Retrieval│
        │ Filtering       │        │                  │
        │                 │        │ Sentence         │
        │ Truncated SVD   │        │ Transformers     │
        └────────┬────────┘        └─────────┬────────┘
                 │                           │
                 │                           │
                 └─────────────┬─────────────┘
                               ▼
                    ┌──────────────────────┐
                    │ Candidate Generation │
                    │ & Score Normalization│
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  Hybrid Ensemble     │
                    │      Scoring         │
                    │                      │
                    │ α·CF + (1-α)·Semantic│
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Top-K Candidates   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Llama 3.2 LLM     │
                    │ Re-Ranking & Pitch   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Personalized Movie   │
                    │ Recommendations      │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   LLM-as-a-Judge     │
                    │ Quality Assessment   │
                    └──────────────────────┘
```

---

## 📊 Experimental Results

### 1. Alpha (`α`) Hyperparameter Grid Search

The following experiment evaluates how the balance between collaborative filtering and semantic retrieval affects ranking performance.

|     α | Collaborative Weight | Semantic Weight |      MRR |  NDCG@10 | Interpretation                         |
| ----: | -------------------: | --------------: | -------: | -------: | -------------------------------------- |
| `0.0` |                   0% |            100% | `0.0000` | `0.0000` | Pure semantic retrieval                |
| `0.1` |                  10% |             90% | `0.0000` | `0.0000` | Limited collaborative signal           |
| `0.2` |                  20% |             80% | `0.0000` | `0.0000` | Limited collaborative signal           |
| `0.3` |                  30% |             70% | `0.0100` | `0.0289` | Target items begin surfacing           |
| `0.4` |                  40% |             60% | `0.0143` | `0.0333` | Ranking improvement                    |
| `0.5` |                  50% |             50% | `0.0167` | `0.0356` | Balanced hybrid baseline               |
| `0.6` |                  60% |             40% | `0.0250` | `0.0431` | Stronger collaborative signal          |
| `0.7` |                  70% |             30% | `0.0333` | `0.0500` | Strong-performing hybrid configuration |
| `0.8` |                  80% |             20% | `0.0333` | `0.0500` | Same measured performance              |
| `0.9` |                  90% |             10% | `0.0333` | `0.0500` | Same measured performance              |
| `1.0` |                 100% |              0% | `0.0333` | `0.0500` | Pure CF baseline                       |

### Key Finding

The experiment shows that the evaluated benchmark is increasingly driven by collaborative signals as `α` increases. Performance reaches the observed maximum at `α = 0.7` and remains unchanged through the pure-CF configuration.

This result demonstrates the importance of validating hybrid weights empirically rather than assuming that adding semantic retrieval automatically improves ranking accuracy.

---

## 🤖 LLM-as-a-Judge

The system also evaluates recommendations using Llama 3.2 with structured JSON output.

### Example Assessment

```json
{
  "relevance_score": 2,
  "serendipity_score": 3,
  "reasoning": "The recommended movies do not directly match the user's explicit taste, but Johnny Mnemonic shares similar themes of technology and action, and Sneakers and Short Cuts have a similar tone and style to Get Shorty."
}
```

The structured output allows the evaluation pipeline to programmatically capture both quantitative scores and qualitative reasoning.

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/GenAI-Recommender-System.git
cd GenAI-Recommender-System
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Set Up Ollama

Install and run Ollama locally, then pull the Llama 3.2 model:

```bash
ollama run llama3.2
```

The local model is used for:

* User taste profiling
* Recommendation explanations
* Candidate re-ranking
* LLM-as-a-Judge evaluation

---

### 5. Build the ChromaDB Vector Store

Generate embeddings for the movie plot summaries:

```bash
python3 src/build_vector_db.py
```

This step only needs to be performed when the vector database needs to be created or rebuilt.

---

### 6. Run Recommendation Evaluation

Evaluate MRR and NDCG@10:

```bash
python3 src/evaluate_metrics.py
```

Run the `α` hyperparameter grid search:

```bash
python3 src/alpha_grid_search.py
```

Run the automated LLM quality assessment:

```bash
python3 src/llm_judge.py
```

---

### 7. Launch the Streamlit Application

```bash
streamlit run app.py
```

Then open the Streamlit application in your browser at:

```text
http://localhost:8501
```

---

## 🎯 Project Highlights

This project demonstrates practical experience with:

* **Collaborative Filtering**
* **Matrix Factorization**
* **Truncated SVD**
* **Dense Vector Retrieval**
* **Sentence Transformers**
* **ChromaDB**
* **Retrieval-Augmented Generation**
* **Local LLM inference**
* **LLM-based re-ranking**
* **Hybrid recommendation systems**
* **Information Retrieval evaluation**
* **MRR and NDCG**
* **Hyperparameter optimization**
* **LLM-as-a-Judge evaluation**
* **Structured JSON generation**
* **Streamlit application development**
* **MLOps-oriented quality assessment**

The architecture combines **classical recommender-system algorithms, modern vector retrieval, generative AI, and quantitative evaluation** into a single end-to-end recommendation platform.
