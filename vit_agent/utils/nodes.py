from vit_agent.utils.state import AgentState
from langchain_postgres import PGVector
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from config import settings
from langchain_core.prompts import ChatPromptTemplate
from urllib.parse import quote_plus
from langchain_core.messages import AIMessage

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
password = quote_plus(settings.SUPABASE_PASS)
connection = "postgresql://postgres.jppldfuasbacvumkjfln:vitisbest@aws-1-ap-south-1.pooler.supabase.com:6543/postgres"
collection_name = "vit_docs"
vector_store = PGVector(
    embeddings=embeddings,
    collection_name=collection_name,
    connection=connection,
    use_jsonb=True,
)

template = '''You are a helpful assistant. Answer the question based on the following context if it is relevant. If the context is not relevant, answer as a general conversational AI.

Context: {context}

Question: {question}

Answer:'''
prompt = ChatPromptTemplate.from_template(template)


def get_last_user_message(messages):
    # Handles HumanMessage(content=[{'type': 'text', 'text': 'hi'}], ...)
    for msg in reversed(messages):
        if hasattr(msg, "content"):
            content = msg.content
            # If content is a list of dicts with 'text' keys
            if isinstance(content, list) and content and isinstance(content[0], dict) and "text" in content[0]:
                # Return the last non-empty text
                for part in reversed(content):
                    if part.get("text") and isinstance(part["text"], str) and part["text"].strip():
                        return part["text"].strip()
            # If content is a plain string
            if isinstance(content, str) and content.strip():
                return content.strip()
        if isinstance(msg, dict) and "content" in msg:
            content = msg["content"]
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""

def retrieve(state: AgentState):
    print(f"DEBUG: state.messages = {state.messages}")  # Debug print
    question = get_last_user_message(state.messages)
    print(f"DEBUG: extracted question = '{question}'")  # Debug print
    if not question or not question.strip():
        raise ValueError("No user question found in messages. Please provide a non-empty question.")
    retrieved_docs = vector_store.similarity_search(question)
    return {"documents": retrieved_docs}


def generate(state: AgentState):
    docs_content = "\n\n".join(doc.page_content for doc in state.documents)
    question = get_last_user_message(state.messages)
    print(f"DEBUG: docs_content = {docs_content[:200]}")  # Print first 200 chars
    print(f"DEBUG: question = {question}")
    messages = prompt.invoke({"question": question, "context": docs_content})
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.7,
    )
    response = llm.invoke(messages)
    print(f"DEBUG: LLM response = {response.content}")
    return {
        "answer": response.content,
        "messages": [AIMessage(content=response.content)],
    }