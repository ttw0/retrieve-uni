"""Dataset adapters for the benchmarks used by Retrieve-Uni."""

from .base import DatasetAdapter, PreparedDataset
from .freshqa_zh import FreshQAZHAdapter
from .hotpotqa import HotpotQAAdapter
from .natural_questions import NaturalQuestionsAdapter
from .triviaqa import TriviaQAAdapter
from .webqa import WebQAAdapter

ADAPTERS = {
    "webqa": WebQAAdapter,
    "freshqa_zh": FreshQAZHAdapter,
    "nq": NaturalQuestionsAdapter,
    "natural_questions": NaturalQuestionsAdapter,
    "triviaqa": TriviaQAAdapter,
    "hotpotqa": HotpotQAAdapter,
}

__all__ = [
    "ADAPTERS",
    "DatasetAdapter",
    "PreparedDataset",
    "FreshQAZHAdapter",
    "HotpotQAAdapter",
    "NaturalQuestionsAdapter",
    "TriviaQAAdapter",
    "WebQAAdapter",
]
