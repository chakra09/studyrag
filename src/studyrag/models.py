from dataclasses import asdict, dataclass, field


@dataclass
class Block:
    """One piece of a parsed page, before chunking."""

    page: int
    kind: str  # "heading" | "text" | "table"
    text: str
    level: int = 0  # heading depth, 1 = biggest


@dataclass
class Chunk:
    id: str
    source: str  # file name
    doc_type: str  # "notes" or "exam"
    page_start: int
    page_end: int
    section: str  # heading path, e.g. "Deadlocks > Banker's algorithm"
    text: str
    kind: str = "text"  # "text" | "table" | "question"

    @property
    def header(self) -> str:
        # contextual header that gets embedded together with the text, so a chunk
        # that just says "it has 4 conditions" still knows it's about deadlocks
        return f"{self.source} | {self.section}" if self.section else self.source

    def for_embedding(self) -> str:
        return f"{self.header}\n{self.text}"

    def page_label(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Hit:
    chunk: Chunk
    score: float  # final score used for ordering
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


@dataclass
class Citation:
    n: int
    source: str
    pages: str
    section: str
    snippet: str


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False  # true if the provider didn't report usage and we guessed


@dataclass
class Timings:
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    ttft_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    extra: dict = field(default_factory=dict)
