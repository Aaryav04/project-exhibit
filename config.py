from dotenv import load_dotenv

load_dotenv()

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
	SUPABASE_PASS: str
	SUPABASE_HOST: str
	SUPABASE_PORT: int

	DATASET_PATH: str = "./data/dataset.csv"

	model_config = SettingsConfigDict(
		env_file='.env',
		env_file_encoding='utf-8',
		extra='ignore'
	)

settings = Settings()