from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

model = SentenceTransformer(MODEL_NAME, local_files_only=False)


def embed(texts: list[str], normalize_embeddings: bool = False):
    return model.encode(
        texts,
        normalize_embeddings=normalize_embeddings,
    )
