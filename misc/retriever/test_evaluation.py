from llama_index.llms.ollama import Ollama
from retriever.prompt_templates import FAITHFULNESS_TEMPLATE

from llama_index.core.evaluation import FaithfulnessEvaluator, AnswerRelevancyEvaluator, RelevancyEvaluator, CorrectnessEvaluator
from time import perf_counter
import json

# ====== SETUP ======

llm = Ollama(
    model="qwen2.5:3b",
    temperature=0.0,
)

faithfullness_evaluator = FaithfulnessEvaluator(llm=llm)
answerrelevancy_evaluator = AnswerRelevancyEvaluator(llm=llm)
relevancy_evaluator = RelevancyEvaluator(llm=llm)
correctness_evaluator = CorrectnessEvaluator(llm=llm)


# ====== CONTENT ====== 

context = """
Creatine supplementation can improve performance
during high-intensity exercise. A daily intake
of 3-5 grams is commonly recommended.
"""
query= "How much creatine should I take daily?"

answer = """
Take 20 grams daily
"""
reference = "A daily intake between 3 to 5 grams is recommended."

# ====== RESULTS ======

# result = faithfullness_evaluator.evaluate(
#     response=answer,
#     contexts=[context]
# )

# result = answerrelevancy_evaluator.evaluate(
#     query=query,
#     response=answer
# )

# result = relevancy_evaluator.evaluate(
#     query=query,
#     response=answer,
#     contexts=[context]
# )

result = correctness_evaluator.evaluate(
    query=query,
    response=answer,
    reference=reference
)


# ====== PRINT ======

print(f"Passing: {result.passing}")
print(f"Score: {result.score}")
print(f"Feedback: {result.feedback}")

# print(result.invalid_result)
# print(result.invalid_reason)











# ====== MANUAL CHECKING ======

# messages = FAITHFULNESS_TEMPLATE.format_messages(
#     context=context,
#     answer=answer
# )

# print("Calculating Faithfulness...\n")
# start = perf_counter()
# response = llm.chat(messages)
# evaluation_time = perf_counter() - start
# result = json.loads(response.message.content)

# claims = result["claims"]
# # print(type(claims))
# supported = sum(claim["supported"] for claim in claims)
# score = supported/len(claims) if claims else None

# # print(claims)
# for claim in claims:
#     print(claim)
#     print("\n")

# print(supported)
# print(len(claims))
# print(score)

# print(f"\n\nEvaluation time: {evaluation_time:2f}")