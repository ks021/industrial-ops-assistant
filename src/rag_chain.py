import os
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

try:
    from src.vector_store import load_vector_store
except ModuleNotFoundError:
    from vector_store import load_vector_store

load_dotenv()


def get_llm():
    """初始化 DeepSeek 大模型，故障排查场景调低温度保证严谨性"""
    return ChatOpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        model=os.getenv("LLM_MODEL"),
        temperature=0.2,
        max_tokens=1024,
    )


class SimpleRAGChain:
    """兼容当前 LangChain 1.x 的轻量 RAG 链实现，保留 invoke() 接口。"""

    def __init__(self, vector_store, llm):
        self.vector_store = vector_store
        self.retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        self.llm = llm

    def _rewrite_query(self, chat_history, user_input):
        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是检索助手。根据历史对话，把用户问题改写成更适合检索的独立查询语句，只输出查询语句，不要解释。"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])
        result = (rewrite_prompt | self.llm).invoke({
            "chat_history": chat_history,
            "input": user_input,
        })
        return result.content.strip()

    def _build_context(self, docs):
        context_parts = []
        for doc in docs:
            source = doc.metadata.get("source", "未知来源")
            context_parts.append(f"[来源：{source}]\n{doc.page_content}")
        return "\n\n---\n\n".join(context_parts)

    def invoke(self, inputs: Dict[str, Any]):
        chat_history = inputs.get("chat_history", [])
        user_input = inputs["input"]
        rewritten_query = self._rewrite_query(chat_history, user_input)
        docs = self.retriever.invoke(rewritten_query)
        context = self._build_context(docs)

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是专业的工业设备故障排查工程师。严格依据以下检索到的知识库内容回答问题。
请遵循规则：
1. 只使用知识库中的内容回答，不要编造。
2. 明确给出故障现象、排查步骤、原因和解决方案。
3. 若检索结果不足，直接说明“当前知识库未收录该故障的相关信息”。
4. 如涉及设备型号、参数、故障码，要精确引用检索内容。

检索上下文：
{context}"""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])

        answer = (qa_prompt | self.llm).invoke({
            "context": context,
            "chat_history": chat_history,
            "input": user_input,
        })

        return {
            "answer": answer.content,
            "context": docs,
            "query": rewritten_query,
        }


def build_rag_chain():
    """构建兼容当前版本的 RAG 问答链。"""
    vector_store = load_vector_store()
    llm = get_llm()
    rag_chain = SimpleRAGChain(vector_store=vector_store, llm=llm)
    print("✅ RAG 问答链构建完成，支持多轮对话与来源溯源")
    return rag_chain


def test_rag_chain():
    """测试 RAG 问答效果：单轮问题 + 多轮追问 + 参数查询"""
    rag_chain = build_rag_chain()
    chat_history = []

    print("\n" + "=" * 60)
    print("测试1：单轮故障排查问题")
    print("=" * 60)
    question1 = "ASD-B2驱动器报AL001故障，怎么排查？"
    result = rag_chain.invoke({"input": question1, "chat_history": chat_history})
    print(f"问：{question1}")
    print(f"答：{result['answer']}")
    chat_history.append(HumanMessage(content=question1))
    chat_history.append(AIMessage(content=result['answer']))
    print(f"\n参考来源：{[doc.metadata.get('source', '未知') for doc in result['context']]}")

    print("\n" + "=" * 60)
    print("测试2：多轮追问（验证记忆功能）")
    print("=" * 60)
    question2 = "这个故障通常是什么原因导致的？"
    result = rag_chain.invoke({"input": question2, "chat_history": chat_history})
    print(f"问：{question2}")
    print(f"答：{result['answer']}")
    chat_history.append(HumanMessage(content=question2))
    chat_history.append(AIMessage(content=result['answer']))

    print("\n" + "=" * 60)
    print("测试3：设备参数查询")
    print("=" * 60)
    question3 = "750W的伺服驱动器型号是什么，额定电流多少？"
    result = rag_chain.invoke({"input": question3, "chat_history": chat_history})
    print(f"问：{question3}")
    print(f"答：{result['answer']}")


if __name__ == "__main__":
    test_rag_chain()
