import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    openai_base_url: str = os.getenv("OPENAI_BASE_URL")
    openai_api_key: str = os.getenv("OPENAI_API_KEY")
