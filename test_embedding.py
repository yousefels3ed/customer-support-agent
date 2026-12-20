from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import math

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

sentences = [
    "How much is the visit fee?",
    "Visit fee: 50 AED, deducted from the repair cost",
    "Warranty: 30 days on all work",
]

vectors = embeddings.embed_documents(sentences)


def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)


print("Fee line:", similarity(vectors[0], vectors[1]))
print("Warranty line:", similarity(vectors[0], vectors[2]))

with open("company.txt", encoding="utf-8") as file:
    lines = [line.strip() for line in file if line.strip()]

print(lines)

line_vectors = embeddings.embed_documents(lines)
print(len(line_vectors), len(line_vectors[0]))