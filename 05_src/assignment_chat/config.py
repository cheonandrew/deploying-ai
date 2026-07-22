"""Store Axon's paths, limits, model names, and course-gateway settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
REPOSITORY_DIR = PROJECT_DIR.parents[1]
# 1.1 – Read local environment files. These are `gitignored`, and exported terminal variables work in the same way.
load_dotenv(REPOSITORY_DIR / ".env")
load_dotenv(REPOSITORY_DIR / ".secrets")

# 1.2 – Define all local corpus paths relative to this assignment folder.
DATA_DIR = PROJECT_DIR / "data"
SOURCE_PDF_DIR = DATA_DIR / "source_pdfs_local"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma_db"
MANIFEST_PATH = PROCESSED_DIR / "corpus_manifest.json"

COLLECTION_NAME = os.getenv("AXON_COLLECTION_NAME", "axon_olfaction_memory")
COLLECTION_DISPLAY_NAME = os.getenv(
    "AXON_COLLECTION_DISPLAY_NAME", "Olfaction and Memory"
)

# 1.3 – Store corpus and input limits in one place so the services share them.
CHUNK_SIZE = int(os.getenv("AXON_CHUNK_SIZE", "1800"))
CHUNK_OVERLAP = int(os.getenv("AXON_CHUNK_OVERLAP", "250"))
DEFAULT_TOP_K = int(os.getenv("AXON_TOP_K", "5"))
MAX_TOP_K = 12
MAX_INPUT_CHARS = 4000

# 1.4 – Define the external API and model settings used by Axon's services.
EUROPE_PMC_URL = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
)
REQUEST_TIMEOUT_SECONDS = 15

GATEWAY_BASE_URL = (
    "https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/prod/openai/v1"
)
CHAT_MODEL = os.getenv("MODEL", os.getenv("AXON_CHAT_MODEL", "gpt-4o-mini"))
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", os.getenv("AXON_EMBEDDING_MODEL", "text-embedding-3-small")
)


def using_gateway() -> bool:
    """Return ``True`` when Axon should use the course API gateway."""

    return os.getenv("USE_GATEWAY", "FALSE").upper() == "TRUE"


def require_openai_credentials() -> None:
    """Check that the selected API route has its required environment variable."""

    variable = "API_GATEWAY_KEY" if using_gateway() else "OPENAI_API_KEY"
    if not os.getenv(variable):
        raise RuntimeError(
            f"Missing {variable}. Add it to your environment before using "
            "OpenAI-backed Axon features."
        )
