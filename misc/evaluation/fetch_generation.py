import json
from app.services.retriever.retrieval_pipeline import RetrievalPipeline

with open("misc/evaluation_docs/evaluation_dataset.json", "r") as file:
    dataset = json.load(file)

pipeline = RetrievalPipeline()
results = []

for i, sample in enumerate(dataset, start=1):
    print(f"\n===== Sample {i}/{len(dataset)} =====")
    
    pipeline.memory.reset()

    result = pipeline.query(sample["query"])
    result["reference"] = sample["reference"]

    results.append(result)

with open("misc/evaluation_docs/response_results.json", "w") as file:
    json.dump(results, file, indent=4)