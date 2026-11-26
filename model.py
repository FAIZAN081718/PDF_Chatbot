from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from config import GROQ_API_KEY, GROQ_MODEL, EMBED_MODEL


class LLM:

    def __init__(self):

        self.llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model=GROQ_MODEL,
            temperature=0
        )

    def get_model(self):

        return self.llm


class EMBEDDING:

    def __init__(self):

        self.embedding = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

    def get_model(self):

        return self.embedding