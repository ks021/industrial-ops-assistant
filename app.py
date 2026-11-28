import os
import socket

import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage

from src.rag_chain import build_rag_chain

RAG_CHAIN = None
chat_history = []


def get_free_port():
    """获取当前机器上一个可用的端口，避免 7860 被占用。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = int(os.getenv("GRADIO_SERVER_PORT", str(get_free_port())))


def get_rag_chain():
    """懒加载 RAG 链，避免应用启动时立即下载模型导致卡死。"""
    global RAG_CHAIN
    if RAG_CHAIN is None:
        RAG_CHAIN = build_rag_chain()
    return RAG_CHAIN


def chat(user_input, history):
    """
    Gradio对话处理函数：接收用户问题，调用RAG链返回答案和参考来源
    """
    global chat_history

    if history is None:
        history = []
    if not user_input or not str(user_input).strip():
        return "", history

    try:
        rag_chain = get_rag_chain()
        result = rag_chain.invoke({
            "input": user_input,
            "chat_history": chat_history,
        })

        answer = result["answer"]
        sources = list({doc.metadata.get("source", "未知来源") for doc in result["context"]})
        source_text = "\n\n📚 参考来源：" + "、".join(sources)
        full_answer = answer + source_text

        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=answer))

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": full_answer})
        return "", history
    except Exception as exc:
        error_msg = (
            "知识库初始化或检索失败，请确认向量库与嵌入模型已完成缓存，或稍后重试。\n"
            f"错误详情：{exc}"
        )
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": error_msg})
        return "", history


def clear_history():
    """清空所有对话历史"""
    global chat_history
    chat_history = []
    return [], []


with gr.Blocks(title="工业设备故障排查智能助手") as demo:
    gr.Markdown("# 🏭 工业设备故障排查智能助手")
    gr.Markdown("基于台达ASD-B2伺服驱动器知识库，支持故障排查、参数查询、多轮上下文追问")

    chatbot = gr.Chatbot(height=520, label="对话窗口")
    msg = gr.Textbox(label="输入问题", placeholder="例如：驱动器报AL001故障怎么排查？")

    with gr.Row():
        submit_btn = gr.Button("发送", variant="primary")
        clear_btn = gr.Button("清空对话")

    msg.submit(chat, inputs=[msg, chatbot], outputs=[msg, chatbot])
    submit_btn.click(chat, inputs=[msg, chatbot], outputs=[msg, chatbot])
    clear_btn.click(clear_history, outputs=[msg, chatbot])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=PORT, share=False, theme=gr.themes.Soft())
