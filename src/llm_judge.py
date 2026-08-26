import pandas as pd
import ollama
import json

print("Initializing LLM-as-a-Judge Evaluator...")

# Let's simulate a user profile and the Top 3 movies our hybrid engine just recommended
user_history = "Get Shorty (1995), Twelve Monkeys (1995), Babe (1995)"
recommended_movies = [
    "Short Cuts (1993)",
    "Johnny Mnemonic (1995)",
    "Sneakers (1992)"
]

# Create a strict prompt that forces the LLM to output ONLY valid JSON
judge_prompt = f"""
You are an expert Recommender Systems Evaluator. 
A user has watched and loved: {user_history}

The AI system recommended these 3 movies: {', '.join(recommended_movies)}

Evaluate these recommendations as a whole. Provide a score from 1 to 5 for:
1. 'relevance': How well do these match the user's explicit taste?
2. 'serendipity': How surprisingly good are these (not just obvious sequels)?

You must respond ONLY in raw JSON format using this exact schema:
{{
    "relevance_score": int,
    "serendipity_score": int,
    "reasoning": "string (1 brief sentence)"
}}
"""

print("\nAsking Llama 3.2 to evaluate the recommendations and return JSON...")

# We use format='json' to force Ollama's structured output mode
response = ollama.chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': judge_prompt}],
    format='json'
)

# Parse the JSON back into a Python dictionary
try:
    evaluation_result = json.loads(response['message']['content'])
    print("\n================ LLM JUDGE OUTPUT ================")
    print(f"Relevance Score:   {evaluation_result.get('relevance_score')}/5")
    print(f"Serendipity Score: {evaluation_result.get('serendipity_score')}/5")
    print(f"Judge Reasoning:   {evaluation_result.get('reasoning')}")
    print("==================================================")
except json.JSONDecodeError:
    print("Error: The LLM did not return valid JSON.")
    print("Raw output:", response['message']['content'])