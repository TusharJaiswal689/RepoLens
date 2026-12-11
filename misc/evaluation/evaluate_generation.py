import json
import asyncio

from llama_index.llms.ollama import Ollama
from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    AnswerRelevancyEvaluator,
    CorrectnessEvaluator
)

llm = Ollama(
    model="qwen2.5:3b",
    temperature=0.0
)

faithfulness = FaithfulnessEvaluator(llm=llm)
relevancy = RelevancyEvaluator(llm=llm)
answer_relevancy = AnswerRelevancyEvaluator(llm=llm)
correctness = CorrectnessEvaluator(llm=llm)

with open("misc/evaluation_docs/evaluation_results.json", "r") as file:
    results = json.load(file)

async def evaluate_sample(sample):
    query = sample["query"]
    answer = sample["answer"]
    contexts = sample["contexts"]
    reference = sample["reference"]

    return {
        "faithfulness": await faithfulness.aevaluate(
            response=answer,
            contexts=contexts
        ),
        "relevancy": await relevancy.aevaluate(
            query=query,
            response=answer,
            contexts=contexts
        ),
        "answer_relevancy": await answer_relevancy.aevaluate(
            query=query,
            response=answer
        ),
        "correctness": await correctness.aevaluate(
            query=query,
            response=answer,
            reference=reference
        )
    }

async def main():
    for i, sample in enumerate(results, start=1):
        print(f"Evaluating {i}/{len(results)}")

        evaluations = await evaluate_sample(sample)

        sample["evaluations"] = {
            name: {
                "score": result.score,
                "passing": result.passing,
                "feedback": result.feedback,
                "invalid_result": result.invalid_result,
                "invalid_reason": result.invalid_reason
            }
            for name, result in evaluations.items()
        }

    with open("misc/evaluation_docs/evaluated_results.json", "w") as file:
        json.dump(results, file, indent=4)


if __name__=="__main__":
    asyncio.run(main())