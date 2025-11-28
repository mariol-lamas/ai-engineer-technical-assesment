from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from src.db.vectorstore import LocalVectorStore
from src.model.model import ModelTrainer
from src.processors.enricher import EnrichmentEngine
from src.processors.text_processor import TextPreprocessor
from src.processors.dataset_builder import EnrichedDatasetBuilder
from datasets import load_dataset
import pandas as pd


app = FastAPI()

@app.post("/process_dataset")
def process_dataset():
    try:
        # Inicializar componentes
        dataset = load_dataset("imdb")
        train_df = pd.DataFrame(dataset['train'])
        test_df = pd.DataFrame(dataset['test'])

        # Sample subset for quicker development
        train_df = train_df.sample(n=5000, random_state=42)
        test_df = test_df.sample(n=10, random_state=42)
        vstore = LocalVectorStore()
        vstore.build_vector_db(train_df, test_df, text_column="text", label_column="label")

        procesor = TextPreprocessor()
        enricher = EnrichmentEngine()
        builder = EnrichedDatasetBuilder(procesor, enricher, max_workers=8)
        enriched_train_df = builder.build(train_df, type="train")
        enriched_test_df = builder.build(test_df, type="test")


        # Procesamos el set de datos
        return JSONResponse(status_code=200,content={"message": "Dataset processed successfully."})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/train_model")
def train_model():
    try:    
        # Inicializar componentes
        procesor = TextPreprocessor()
        enricher = EnrichmentEngine()
        builder = EnrichedDatasetBuilder(procesor, enricher, max_workers=8)
        train_data = builder.load_enriched_dataset(type="train")
        test_data = builder.load_enriched_dataset(type="test")
        trainer = ModelTrainer(train_data, target_col="label", df_test=test_data)
        model, metrics = trainer.train(epochs=5, batch_size=32)
        trainer.save_model("lstm_hybrid_model.joblib")

        return JSONResponse(status_code=200, content={"message": "Model trained successfully.",
                                    "metrics": metrics})
    except Exception as e:
        print(e)
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/predict")
def predict(query: str):
    # Cargar vector store y modelo entrenado
    vstore = LocalVectorStore()

    model_trainer = ModelTrainer()  # Se debería inicializar con los datos correctos
    model = model_trainer.load_model("lstm_hybrid_model.joblib")

    # Realizar consulta en vector store
    similar_items = vstore.query(query, k=3)

    # Preprocesar consulta
    procesor = TextPreprocessor()
    enricher = EnrichmentEngine()
    builder = EnrichedDatasetBuilder(procesor, enricher, enricher)
    processed_query = builder._process_row({"text": query, "label": None})
    prediction, confianza = model_trainer.predict(
        processed_query, 
        model=model
    )


    return JSONResponse(content={
        "sentiment": prediction,
        "confidence": float(confianza),
        "similar_reviews": similar_items,
    })