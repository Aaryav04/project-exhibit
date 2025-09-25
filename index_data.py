# TODO:
# https://www.youtube.com/watch?v=o9CT5ohRHzY



from config import settings
from utils import load_csv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


connection = "postgresql://postgres.jppldfuasbacvumkjfln:vitisbest@aws-1-ap-south-1.pooler.supabase.com:6543/postgres"
# from urllib.parse import quote_plus
# password = quote_plus(settings.SUPABASE_PASS)
# connection = f"postgresql://postgres:{password}@{settings.SUPABASE_HOST}:{settings.SUPABASE_PORT}/postgres"
collection_name = "vit_docs"

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=collection_name,
    connection=connection,
    use_jsonb=True,
)

data = load_csv(settings.DATASET_PATH)

import time
batch_size = 5
for i in range(0, len(data), batch_size):
    batch = data[i:i+batch_size]
    batch_ids = [doc.metadata["row"] for doc in batch]
    print(f"[DEBUG] Indexing batch {i//batch_size+1}: rows {i} to {i+len(batch)-1}, ids: {batch_ids}")
    try:
        vector_store.add_documents(batch, ids=batch_ids)
        print(f"[DEBUG] Successfully indexed batch {i//batch_size+1}")
    except Exception as e:
        print(f"[ERROR] Failed to index batch {i//batch_size+1}: {e}")
        raise
    if i + batch_size < len(data):
        print(f"Sleeping for 30 seconds before next batch... ({i//batch_size+1}/{(len(data)+batch_size-1)//batch_size})")
        time.sleep(30)