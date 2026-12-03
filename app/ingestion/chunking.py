import re

from typing import Sequence

from llama_index.core.node_parser import MarkdownNodeParser,SentenceSplitter
from llama_index.core.schema import BaseNode,TransformComponent


class DocumentChunker(TransformComponent):

    sentence_splitter: SentenceSplitter
    markdown_parser: MarkdownNodeParser

    structure_aware: bool = True

    @staticmethod
    def enrich_section_metadata(nodes: Sequence[BaseNode]):

        for node in nodes:

            match = re.match(
                r"^#{1,6}\s+(.+)$",
                node.get_content().lstrip(),
                re.MULTILINE,
            )

            if match:
                node.metadata["section"] = (
                    match.group(1).strip()
                )

        return nodes

    def __call__(self,nodes: Sequence[BaseNode],**kwargs,) -> Sequence[BaseNode]:

        chunks = []

        for node in nodes:

            document_type = node.metadata["document_type"]

            if self.structure_aware and document_type in (
                ".pdf", ".md"
            ):

                section_nodes = self.markdown_parser(
                    [node], **kwargs
                )

                self.enrich_section_metadata(section_nodes)

                chunks.extend(
                    self.sentence_splitter(
                        section_nodes, **kwargs
                    )
                )

            else:

                chunks.extend(
                    self.sentence_splitter(
                        [node], **kwargs
                    )
                )

        return chunks