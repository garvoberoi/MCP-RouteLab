"""Domain models shared by the catalog, retrieval and gateway layers."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolRecord(BaseModel):
    """One tool from a catalog, in the shape the router indexes."""

    tool_id: str = Field(description="Unique id, '<server>::<tool name>'.")
    server: str
    name: str
    description: str
    parameters: dict[str, str] = Field(default_factory=dict)
    input_schema: dict[str, Any] | None = None

    @property
    def search_text(self) -> str:
        """The text retrieval strategies index.

        Hyphens and underscores in the tool name become spaces so that
        'extract-web-data' matches the words 'extract', 'web' and 'data'.
        """
        spoken_name = self.name.replace("-", " ").replace("_", " ")
        parts = [self.server, spoken_name, self.description, *self.parameters]
        return " ".join(part for part in parts if part)


class SearchHit(BaseModel):
    """One ranked result from a retriever."""

    tool_id: str
    score: float
    rank: int = Field(ge=1, description="1-based position, best first.")


QueryStyle = Literal["precise", "casual", "vague"]


class EvalQuery(BaseModel):
    """One evaluation question and the tools that count as correct answers."""

    query_id: str
    query: str
    style: QueryStyle
    relevant_tool_ids: list[str] = Field(min_length=1)
    source: Literal["generated", "gold"] = "generated"
