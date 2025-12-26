from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd


def generate_embeddings(model_name, texts, device='cpu', work_directory=None, file_name=None):
    #embeddingleri getirmek için dinamik ve merkezi bir fonksiyon oluşturuldu
    print("Loading embeddings...")
    try:
        print("read embeddings from ready file.")
        embedding_result = pd.read_csv(work_directory + "/dataset/" + file_name + ".csv")
    except:
        model = SentenceTransformer(model_name)
        embedding_result = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True,
                                        show_progress_bar=True, batch_size=100, device=device).tolist()
        pd.DataFrame(embedding_result).to_csv(work_directory + "/dataset/" + file_name + ".csv", index=False)
        print("embeddings saved successfully")

    print("Embeddings generated")
    return embedding_result
