import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool

# 导入项目已有模块
try:
    from src.vector_store import load_vector_store
    from src.data_process import process_structured_csv
except ModuleNotFoundError:
    from vector_store import load_vector_store
    from data_process import process_structured_csv

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent.parent


def get_llm():
    """初始化 DeepSeek 大模型，Agent 场景温度稍高，支持推理"""
    return ChatOpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        model=os.getenv("LLM_MODEL"),
        temperature=0.3,
        max_tokens=1024,
    )


# ========== 自定义工具：Agent 可以调用的能力 ==========

@tool
def fault_knowledge_search(query: str) -> str:
    """
    从故障知识库中检索相关内容，用于回答故障排查、报警代码、故障原因等问题。
    参数: query: 用户的问题描述
    """
    vector_store = load_vector_store()
    results = vector_store.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in results])
    return f"知识库检索结果：\n{context}"


@tool
def get_device_parameter(device_model: str) -> str:
    """
    查询指定型号伺服驱动器的详细参数，包括额定功率、电流、配套电机、保养周期。
    参数: device_model: 设备完整型号，例如 ASD-B2-0721-B
    """
    csv_path = BASE_DIR / "data原始数据集" / "parameters设备参数台账CSV" / "device_parameters.csv"
    docs = process_structured_csv(csv_path)
    for doc in docs:
        if doc.metadata["device_model"] == device_model:
            return doc.page_content
    return f"未找到型号 {device_model} 的参数信息，请核对型号。"


@tool
def calculate_maintenance_hours(run_hours: float, maintenance_cycle: float = 3000) -> str:
    """
    计算设备剩余保养时长，判断是否需要立即保养。
    参数:
        run_hours: 设备已运行小时数
        maintenance_cycle: 保养周期，默认3000小时
    """
    remaining = maintenance_cycle - run_hours
    if remaining <= 0:
        return f"设备已运行 {run_hours} 小时，超出保养周期 {abs(remaining)} 小时，建议立即安排保养。"
    else:
        return f"设备已运行 {run_hours} 小时，距离下次保养还剩 {remaining} 小时，建议按时维护。"


# ========== 构建 Agent ==========

def build_agent():
    """构建工具调用型智能代理"""
    llm = get_llm()
    tools = [fault_knowledge_search, get_device_parameter, calculate_maintenance_hours]

    system_prompt = """你是专业的工业设备运维智能助手，你可以调用工具来完成用户的请求。
请遵循以下规则：
1. 涉及故障排查、报警代码、设备原理的问题，调用 fault_knowledge_search 检索知识库
2. 查询具体型号的详细参数，调用 get_device_parameter
3. 计算保养时长、判断保养时机，调用 calculate_maintenance_hours
4. 优先使用工具获取准确信息，禁止编造数据
5. 回答结构清晰，专业严谨，分点说明结论和依据"""

    graph = create_agent(model=llm, tools=tools, system_prompt=system_prompt)

    class AgentCompatibilityWrapper:
        """兼容旧版 agent.invoke({'input': ...}) 调用方式。"""

        def invoke(self, inputs):
            user_input = inputs["input"] if isinstance(inputs, dict) else str(inputs)
            result = graph.invoke({"messages": [{"role": "user", "content": user_input}]})
            messages = result.get("messages", [])
            if not messages:
                return {"output": "Agent 未返回回答。", "messages": messages}
            return {"output": messages[-1].content, "messages": messages}

    agent_executor = AgentCompatibilityWrapper()
    print("✅ 智能代理构建完成，支持工具调用与多步推理")
    return agent_executor


def test_agent():
    """测试 Agent 的不同能力"""
    agent = build_agent()

    print("\n" + "=" * 60)
    print("测试1：故障排查（自动调用知识库检索工具）")
    print("=" * 60)
    result = agent.invoke({"input": "ASD-B2报AL001故障，怎么排查？"})
    print(f"回答：{result['output']}")

    print("\n" + "=" * 60)
    print("测试2：参数查询（自动调用参数查询工具）")
    print("=" * 60)
    result = agent.invoke({"input": "帮我查一下ASD-B2-0721-B的额定电流和配套电机"})
    print(f"回答：{result['output']}")

    print("\n" + "=" * 60)
    print("测试3：保养计算（自动调用计算工具）")
    print("=" * 60)
    result = agent.invoke({"input": "设备已经运行了2600小时，还能跑多久需要保养？"})
    print(f"回答：{result['output']}")


if __name__ == "__main__":
    test_agent()
