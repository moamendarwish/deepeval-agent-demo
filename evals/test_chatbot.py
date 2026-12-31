import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepeval.evaluate import evaluate
from deepeval.metrics import (
    TurnRelevancyMetric,
    KnowledgeRetentionMetric,
    ConversationCompletenessMetric,
)
from deepeval.models import OllamaModel
from deepeval.test_case import ConversationalTestCase, Turn

from chatbot import chat

turns = []
history = []

for usr_msg in [
    "Hi I placed an order last week, the order ID is ORD-1042",
    "is it going to arrive on time?",
    "what was the ETA you just mentioned?",
    "can i upgrade to express shipping?",
]:
    reply, history, _ = chat(usr_msg, history)
    turns.append(Turn(role="user", content=usr_msg))
    turns.append(Turn(role="assistant", content=reply))

judge_model = OllamaModel(model="llama3.2:1b")

relevancy_metric = TurnRelevancyMetric(threshold=0.5, model=judge_model)
retention_metric = KnowledgeRetentionMetric(threshold=0.5, model=judge_model)
completeness_metric = ConversationCompletenessMetric(threshold=0.5, model=judge_model)

test_case = ConversationalTestCase(
    turns=turns,
)

evaluate(
    test_cases=[test_case],
    metrics=[relevancy_metric, retention_metric, completeness_metric],
)
