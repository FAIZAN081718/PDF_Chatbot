class RETRIEVER:

    def __init__(self, vector_store):

        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 5
            }
        )

    def get_retriever(self):

        return self.retriever