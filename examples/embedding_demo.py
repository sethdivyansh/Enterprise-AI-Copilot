from sentence_transformers import SentenceTransformer


model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


sentences = [
    "Employees can claim travel expenses.",
    "Staff can receive business trip reimbursement.",
    "Employees are entitled to paid annual leave."
]


embeddings = model.encode(
    sentences,
    normalize_embeddings=True,
    convert_to_numpy=True
)


print("Shape:", embeddings.shape)

print("First embedding:")
print(embeddings[0])

print("First 10 dimensions:")
print(embeddings[0][:10])

similarity_matrix = embeddings @ embeddings.T

print(similarity_matrix)