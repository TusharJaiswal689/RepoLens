
from typing import Sequence

from llama_index.core.node_parser import MarkdownNodeParser,SentenceSplitter
from llama_index.core.schema import BaseNode,TransformComponent

from app.services.file_handling.metadata import MetadataNormalizer, MetadataBuilder, MetadataValidator

class DocumentChunker(TransformComponent):

    sentence_splitter: SentenceSplitter
    markdown_parser: MarkdownNodeParser

    structure_aware: bool = True

    def __call__(self,nodes: Sequence[BaseNode],**kwargs,) -> Sequence[BaseNode]:

        chunks = []

        for node in nodes:

            document_type = node.metadata["document_type"]

            if self.structure_aware and document_type in (".pdf", ".md"):

                section_nodes = self.markdown_parser([node], **kwargs)

                MetadataBuilder.enrich_section_metadata(section_nodes)

                MetadataNormalizer.normalize_nodes(section_nodes)

                chunks.extend(self.sentence_splitter(section_nodes, **kwargs))

            else:

                chunks.extend(self.sentence_splitter([node], **kwargs))

        MetadataValidator.validate_nodes(nodes=chunks, documents=nodes)

        return chunks