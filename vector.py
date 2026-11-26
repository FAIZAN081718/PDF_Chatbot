from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec, VectorType

from config import PINECONE_API_KEY, PINECONE_INDEX


class VECTOR:

    def __init__(self):

        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index_name = PINECONE_INDEX

    def create_index(self):

        indexes = [
            index["name"]
            for index in self.pc.list_indexes()
        ]

        if self.index_name not in indexes:

            self.pc.create_index(
                name=self.index_name,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                ),
                vector_type=VectorType.DENSE
            )

    def create_vectorstore(self, docs, embedding):

        self.create_index()

        self.vector_store = PineconeVectorStore.from_documents(
            documents=docs,
            embedding=embedding,
            index_name=self.index_name
        )

        return self.vector_store