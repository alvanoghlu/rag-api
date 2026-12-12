from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

model = SentenceTransformer(MODEL_NAME, local_files_only=True)


def embed(texts: list[str]):
    return model.encode(texts)


texts = [
    "Mənim maaşım nə vaxt veriləcək?",
    "Əmək haqqı hansı tarixdə ödənilir?",
]

embeddings = embed(texts)

print("Vectors shape:", embeddings.shape)
print("Vector dimension:", embeddings.shape[1])
print("Number of sentences:", embeddings.shape[0])

more_texts = [
    "What is my salary payment date?",
    "Bu gün hava çox gözəldir.",
]

more_embeddings = embed(more_texts)

print("More vectors shape:", more_embeddings.shape)