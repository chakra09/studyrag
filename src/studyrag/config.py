"""Runtime settings.

Everything can be overridden with env vars prefixed STUDYRAG_ (or a .env file),
e.g. STUDYRAG_LLM_PROVIDER=groq. Defaults are picked so the whole thing runs
locally for free: bge-small for embeddings, a small cross-encoder for
reranking, and Groq's free tier or a local Ollama model for generation.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# base URLs for providers that speak the OpenAI chat-completions protocol.
# keeping it this way means "switching LLM" is just changing two env vars.
PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "ollama": "http://localhost:11434/v1",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STUDYRAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    index_dir: Path = Path("data/index")
    db_path: Path = Path("data/studyrag.sqlite")

    # --- ingestion ---
    chunk_tokens: int = 280  # rough target, counted in words * 1.3
    chunk_overlap_sentences: int = 1
    ocr_enabled: bool = True
    ocr_lang: str = "eng"

    # --- retrieval ---
    embedder: str = "bge"  # "bge" or "hash" (hash = offline, no model download)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    reranker: str = "cross-encoder"  # "cross-encoder", "lexical" or "none"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    bm25_k: int = 20
    vector_k: int = 20
    rrf_k: int = 60
    final_k: int = 5

    # below this rerank score we don't even call the LLM, we just say we don't know.
    # tuned on eval/testset.jsonl, see docs/tuning.md
    min_evidence_score: float = 0.15

    # --- generation ---
    llm_provider: str = "groq"  # groq | openai | openrouter | gemini | ollama | extractive
    llm_model: str = "llama-3.1-8b-instant"
    llm_api_key: str = ""
    llm_base_url: str = ""  # leave empty to use the provider default above
    llm_temperature: float = 0.1
    llm_max_tokens: int = 600
    llm_timeout_s: float = 60.0
    # USD per 1M tokens, only used for the cost dashboard. Groq free tier = 0.
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0

    # --- caching ---
    cache_enabled: bool = True
    cache_ttl_s: int = 60 * 60 * 24
    semantic_cache_threshold: float = 0.95

    @property
    def resolved_base_url(self) -> str:
        return self.llm_base_url or PROVIDER_BASE_URLS.get(self.llm_provider, "")


@lru_cache
def get_settings() -> Settings:
    return Settings()
