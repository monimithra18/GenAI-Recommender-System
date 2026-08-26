import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

print("Loading data...")
df_wiki = pd.read_csv('data/movie_wiki.csv')
df_wiki = df_wiki.dropna(subset=['wiki_summary'])

print("Loading local embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

print("Generating embeddings locally...")
documents = df_wiki['wiki_summary'].tolist()
metadatas = [{'movie_title': str(title)} for title in df_wiki['movie_title']]
ids = [str(i) for i in range(len(df_wiki))]

# Compute embeddings explicitly via sentence-transformers (avoids any extra database downloads)
embeddings = model.encode(documents, show_progress_bar=True).tolist()

print("Initializing local ChromaDB vector store...")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="movie_wiki_embeddings")

print("Storing documents and pre-computed embeddings in ChromaDB...")
collection.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=ids
)

print(f"Successfully stored {len(documents)} movie summaries in the local vector database!")