from llama_index.core.embeddings import BaseEmbedding
from openai import OpenAI

from ...core.config import Settings


class AirouterEmbedding(BaseEmbedding):
    """OpenAI-compatible embedding via Airouter. Non-OpenAI model names supported."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        api_base: str,
        dimensions: int = 1024,
        batch_size: int = 64,
    ) -> None:
        super().__init__()
        self._model_name = model_name
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._client = OpenAI(api_key=api_key, base_url=api_base)

    @classmethod
    def class_name(cls) -> str:
        return "AirouterEmbedding"

    def _get_text_embedding(self, text: str) -> list[float]:
        resp = self._client.embeddings.create(model=self._model_name, input=[text])
        return resp.data[0].embedding

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            resp = self._client.embeddings.create(model=self._model_name, input=batch)
            out.extend([d.embedding for d in resp.data])
        return out

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def build_embed_model(settings: Settings) -> AirouterEmbedding:
    return AirouterEmbedding(
        model_name=settings.embed_model_id,
        api_key=settings.llm_api_key.get_secret_value(),
        api_base=settings.llm_base_url,
        dimensions=settings.embed_dim,
        batch_size=64,
    )
