from langchain_text_splitters import RecursiveCharacterTextSplitter


class SPLITTER:

    def __init__(self):

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def split(self, documents):

        docs = self.splitter.split_documents(documents)

        print(f"Total chunks created: {len(docs)}")

        return docs