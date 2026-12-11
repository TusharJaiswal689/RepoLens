from llama_index.core.evaluation import (
    AnswerRelevancyEvaluator,
    CorrectnessEvaluator,
    FaithfulnessEvaluator,
)
from llama_index.llms.ollama import Ollama


llm = Ollama(model="qwen2.5:3b", temperature=0.0)
context = (
    "Creatine supplementation can improve performance during "
    "high-intensity exercise. A daily intake of 3-5 grams is commonly recommended."
)
query = "How much creatine should I take daily?"
answer = "Take 20 grams daily"
reference = "A daily intake between 3 to 5 grams is recommended."

evaluations = [
    ("Faithfulness", FaithfulnessEvaluator(llm=llm).evaluate(
        response=answer,
        contexts=[context],
    )),
    ("Answer relevancy", AnswerRelevancyEvaluator(llm=llm).evaluate(
        query=query,
        response=answer,
    )),
    ("Correctness", CorrectnessEvaluator(llm=llm).evaluate(
        query=query,
        response=answer,
        reference=reference,
    )),
]

for name, result in evaluations:
    print(name)
    print("Passing:", result.passing)
    print("Score:", result.score)
    print("Feedback:", result.feedback)
