"""Score an exported eval run with RAGAS.

    studyrag eval --export-ragas eval/reports/ragas.jsonl
    pip install -e ".[ragas]"
    python scripts/ragas-check.py eval/reports/ragas.jsonl

RAGAS needs a judge LLM and embeddings. By default it uses OpenAI (set
OPENAI_API_KEY). To use a free model instead, wrap a LangChain chat model with
ragas.llms.LangchainLLMWrapper and pass it as llm= below. The built-in
`studyrag eval --judge` does a similar faithfulness check without the extra
dependencies.

Note: the RAGAS API moves fast. This was written against the 0.2.x series.
"""

import json
import sys

from ragas import EvaluationDataset, evaluate
from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy


def main(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    dataset = EvaluationDataset.from_list(rows)
    result = evaluate(dataset, metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall()])
    print(result)
    result.to_pandas().to_csv(path.replace(".jsonl", "-scores.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval/reports/ragas.jsonl")
