import numpy as np
import onnxruntime as ort

from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

ONNX_PATH = r"C:\Users\Memo\.cache\huggingface\hub\models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2\snapshots\e8f8c211226b894fcb81acc59f3b34ba3efd5f42\onnx\model.onnx"

texto = "Aguacate"


# ==========================================
# 1. EMBEDDING ORIGINAL — SentenceTransformer
# ==========================================

modelo_original = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

embedding_original = modelo_original.encode([texto])[0]


# ==========================================
# 2. EMBEDDING DIRECTO — ONNX Runtime
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

inputs = tokenizer(
    texto,
    return_tensors="np",
    padding=True,
    truncation=True
)

session = ort.InferenceSession(
    ONNX_PATH,
    providers=["CPUExecutionProvider"]
)

outputs = session.run(
    None,
    {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
        "token_type_ids": inputs["token_type_ids"].astype(np.int64),
    }
)

token_embeddings = outputs[0]

attention_mask = inputs["attention_mask"]

mask = np.expand_dims(attention_mask, axis=-1)

sum_embeddings = np.sum(token_embeddings * mask, axis=1)
sum_mask = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)

embedding_onnx = (sum_embeddings / sum_mask)[0]


# ==========================================
# 3. COMPARACIÓN
# ==========================================

cosine_similarity = np.dot(
    embedding_original,
    embedding_onnx
) / (
    np.linalg.norm(embedding_original)
    * np.linalg.norm(embedding_onnx)
)

print()
print("===== RESULTADOS =====")
print("Original:", embedding_original.shape)
print("ONNX:", embedding_onnx.shape)
print("Similitud:", cosine_similarity)
print("======================")