"""
mlsyskit.llm
~~~~~~~~~~~~
Local-first LLM development toolkit.

Track prompts, responses, costs, and latency.
Build versioned eval datasets. Compare prompt versions.
Guard inputs and outputs — PII, injection, relevance.
No cloud. No signup. No data leaving your machine.
"""

from mlsyskit.llm._tracker import Tracker
from mlsyskit.llm._experiment import Experiment
from mlsyskit.llm._costs import CostCalculator
from mlsyskit.llm._dataset import Dataset, EvalResult, ComparisonResult
from mlsyskit.llm._evaluators import evaluator, list_evaluators
from mlsyskit.llm.guard._guard import Guard, GuardResult

__all__ = [
    "Tracker", "Experiment", "CostCalculator",
    "Dataset", "EvalResult", "ComparisonResult",
    "evaluator", "list_evaluators",
    "Guard", "GuardResult",
]
