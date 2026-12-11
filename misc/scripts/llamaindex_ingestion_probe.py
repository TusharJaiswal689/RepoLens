import inspect

from llama_index.core.ingestion import IngestionPipeline


print(inspect.getsource(IngestionPipeline.run))
