import chromadb
import ollama
from sentence_transformers import SentenceTransformer

# 1. Load Local Embedding Model & Vector DB
print("Loading retrieval pipeline...")
model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="movie_wiki_embeddings")

# 2. Define User Query / Preference Profile
user_query = "I love mind-bending psychological thrillers with unexpected plot twists and deep mystery."
print(f"\nUser Preference: \"{user_query}\"")

# 3. Retrieve Top-K Context Documents from ChromaDB
query_embedding = model.encode(user_query).tolist()
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# 4. Format the Context for the LLM
retrieved_context = ""
for i in range(len(results['ids'][0])):
    title = results['metadatas'][0][i]['movie_title']
    summary = results['documents'][0][i]
    retrieved_context += f"Movie {i+1}: {title}\nPlot Summary: {summary}\n\n"

# 5. Construct the Prompt for Llama 3.2
prompt = f"""You are an expert movie recommender system. 
A user has the following movie preferences:
"{user_query}"

Here are 3 candidate movies retrieved from our database along with their plot summaries:
{retrieved_context}

Based only on the candidate movies above, provide a personalized recommendation to the user. For each movie, give:
1. The title
2. A concise explanation (2-3 sentences) of why this matches their specific preference.
Keep your response concise, engaging, and professional.
"""

# 6. Generate Response using Local Llama 3.2
print("\nGenerating personalized recommendation with Llama 3.2...")
response = ollama.chat(
    model='llama3.2',
    messages=[
        {'role': 'system', 'content': 'You are a helpful AI movie recommendation assistant.'},
        {'role': 'user', 'content': prompt}
    ]
)

print("\n================ RECOMMENDATION OUTPUT ================")
print(response['message']['content'])
print("=======================================================")