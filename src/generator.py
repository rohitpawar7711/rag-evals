from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from src.retriever import build_retriever

load_dotenv()  # loads OPENAI_API_KEY from .env

MODEL = "gpt-4o-mini"

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about the LLM Evals course.\n"
            "Use ONLY the context below. If the answer is not in the context, say:\n"
            "\"I don't know based on the course material.\"\n"
            "Do not add facts from outside the context. Answer in simple English.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def format_context(chunks):
    # label every chunk with its session, so answers can be traced back
    return "\n\n".join(f"[Session {c.metadata['session']}] {c.page_content}" for c in chunks)


def answer_question(question, contexts=None, retriever=None):
    llm = ChatOpenAI(model=MODEL, temperature=0)

    if contexts is None:  # normal use: get the chunks from the retriever
        chunks = (retriever or build_retriever()).invoke(question)
        context_text = format_context(chunks)
        contexts = [c.page_content for c in chunks]
    else:  # testing the generator alone: the chunks are given to us
        context_text = "\n\n".join(contexts)

    messages = PROMPT.format_messages(context=context_text, question=question)
    answer = llm.invoke(messages).content

    # we return the chunks too, because DeepEval needs the "retrieval context"
    return {"answer": answer, "contexts": contexts}


# TRY IT ---- python -m src.generator   (run from the project root)
if __name__ == "__main__":
    result = answer_question("what is regression testing?")
    print(result["answer"])
