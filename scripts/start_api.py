"""Start the standalone prediction API."""

from pathlib import Path

import uvicorn
from dotenv import load_dotenv

if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    uvicorn.run("evos_ml.api.main:app", host="127.0.0.1", port=8000)
