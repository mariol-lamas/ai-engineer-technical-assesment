import os
import pandas as pd
from typing import List, Dict, Any

import chromadb

from langchain_huggingface.embeddings import HuggingFaceEmbeddings


class LocalVectorStore:
    """
    Clase para crear y consultar una base vectorial local con ChromaDB.
    Construye embeddings desde un dataset (train + test) 
    y permite realizar búsquedas por similitud.
    """

    def __init__(
        self,
        persist_dir: str = "./local_chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Configuración inicial del motor vectorial y embeddings.
        """

        self.persist_dir = persist_dir

        # Crear directorio si no existe
        os.makedirs(self.persist_dir, exist_ok=True)

        # Inicializar cliente de Chroma
        self.client = chromadb.PersistentClient(path=self.persist_dir)

        # Configurar embeddings de LangChain
        self.embedder = HuggingFaceEmbeddings(model_name=embedding_model)

    # -------------------------------------------------------------------------
    def build_vector_db(
        self, 
        df_train: pd.DataFrame, 
        df_test: pd.DataFrame,
        text_column: str = "text",
        label_column: str = "label",
        collection_name: str = "reviews_collection"
    ):
        """
        Une train + test, genera embeddings y crea una colección Chroma.
        """

        print("📌 Construyendo la base vectorial local...")

        # Unir ambos datasets
        df = pd.concat([df_train, df_test], ignore_index=True)

        # Resetear colección si existe
        if collection_name in [c.name for c in self.client.list_collections()]:
            print("⚠️ Colección existente encontrada. Borrando...")
            self.client.delete_collection(collection_name)

        # Crear colección
        collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        docs = df[text_column].astype(str).tolist()
        labels = df[label_column].tolist()
        ids = [f"id_{i}" for i in range(len(df))]

        # Generar embeddings
        print("📌 Generando embeddings...")
        embeddings = self.embedder.embed_documents(docs)

        # Añadir a la colección
        print("📌 Insertando documentos en Chroma...")
        collection.add(
            documents=docs,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{"label": int(l)} for l in labels]
        )

        print("✅ Vector DB creada y persistida en:", self.persist_dir)

    # -------------------------------------------------------------------------
    def query(
        self, 
        query_text: str,
        k: int = 3,
        collection_name: str = "reviews_collection"
    ) -> List[Dict[str, Any]]:
        """
        Realiza una búsqueda de similitud y devuelve el top-k 
        con su label asociado.
        """

        # Cargar colección
        collection = self.client.get_collection(collection_name)

        # Embedding de la query
        q_emb = self.embedder.embed_query(query_text)

        # Ejecutar búsqueda
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=k
        )

        # Formatear respuesta
        output = []
        for text, meta in zip(results["documents"][0], results["metadatas"][0]):
            output.append({
                "review_text": text,
                "label": meta["label"]
            })

        return output

