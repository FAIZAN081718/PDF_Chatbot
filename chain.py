from langchain_core.output_parsers import StrOutputParser


class RAG_CHAIN:

    def __init__(self, retriever, prompt, llm):

        self.retriever = retriever
        self.prompt = prompt
        self.llm = llm
        self.chain = None

    def doc_out(self, documents):

        formatted_docs = []

        for i, doc in enumerate(documents, start=1):

            page = doc.metadata.get("page")

            if page is not None:
                page = int(page) + 1
                source_info = f"Source {i} | Page {page}"
            else:
                source_info = f"Source {i}"

            content = doc.page_content

            formatted_docs.append(
                f"[{source_info}]\n{content}"
            )

        return "\n\n".join(formatted_docs)

    def build(self):

        self.chain = (
            {
                "context": self.retriever | self.doc_out,
                "question": lambda x: x
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        return self.chain

    def ask(self, question):

        if self.chain is None:
            self.build()

        return self.chain.invoke(question)