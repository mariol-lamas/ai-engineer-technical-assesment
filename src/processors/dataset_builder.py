from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd

class EnrichedDatasetBuilder:
    def __init__(self, text_processor, enrichment_engine, max_workers=8):
        self.tp = text_processor
        self.en = enrichment_engine
        self.max_workers = max_workers

    def _process_row(self, row):
        """Procesa una sola fila"""
        text = row["text"]
        label = row["label"]

        # 1. Procesamiento base
        processed_text = self.tp.run(text)
        # 2. Features enriquecidos
        enrich_features = self.en.run(processed_text['cleaned_text'])

        # 3. Construir registro enriquecido
        enriched_row = {
            "text": processed_text['cleaned_text'],
            **processed_text['features'],
            "label": label,
            **{k: v for k, v in enrich_features.items() if k != "embedding"}
        }

        return enriched_row
    

    def build(self, df: pd.DataFrame, type: str = "train") -> pd.DataFrame:

        # Convertir filas a lista de diccionarios para procesar
        rows = [row for _, row in df.iterrows()]

        # Procesar en paralelo
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Enviar todas las tareas
            futures = {executor.submit(self._process_row, row): idx for idx, row in enumerate(rows)}
            
            # Recolectar resultados con barra de progreso
            results = [None] * len(rows)
            for future in tqdm(as_completed(futures), total=len(rows), desc="Enriching"):
                idx = futures[future]
                results[idx] = future.result()
        data_processed = pd.DataFrame(results)
        self.save_enriched_dataset(data_processed, type=type)

        return data_processed
    
    def save_enriched_dataset(self, df: pd.DataFrame, filepath: str = "enriched_dataset.csv", type: str = "train"):
        """Guarda el dataset enriquecido en un archivo CSV"""
        try:
            import os
            full_path = os.path.join(type, filepath)
            dir_path = os.path.dirname(full_path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
            df.to_csv(full_path, index=False)
        except Exception as e:
            print(f"Error saving enriched dataset: {e}")
    
    def load_enriched_dataset(self, type: str = "train", filepath: str = "enriched_dataset.csv") -> pd.DataFrame:
        """Carga el dataset enriquecido desde un archivo CSV"""
        try:
            import os
            full_path = os.path.join(type, filepath)
            df = pd.read_csv(full_path)
            return df
        except Exception as e:
            print(f"Error loading enriched dataset: {e}")
            return pd.DataFrame()