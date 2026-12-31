import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import PromptAlignmentMetric, StepEfficiencyMetric
from deepeval.models import OllamaModel
from deepeval.tracing import observe

from agent_instrumented import support_agent as _support_agent


@observe(name="support agent")
def support_agent(user_input: str) -> str:
    return _support_agent(user_input)


judge_model = OllamaModel(model="llama3.2:1b")

step_efficiency = StepEfficiencyMetric(threshold=0.5, model=judge_model)
prompt_alignment = PromptAlignmentMetric(
    prompt_instructions=[
        "You are a friendly customer-support agent. "
        "Use the available tools to answer order and refund questions. "
        "Keep replies short and helpful.",
    ],
    threshold=0.7,
    model=judge_model,
)

dataset = EvaluationDataset(
    goldens=[
        Golden(input="Where is my order ORD-1042?"),
        Golden(input="What is the refund policy for electronics?"),
        Golden(input="I want to return order ORD-2099, what should I do?"),
    ],
)

for golden in dataset.evals_iterator(metrics=[prompt_alignment, step_efficiency]):
    support_agent(golden.input)
