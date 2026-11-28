# 工业设备故障排查智能助手

面向台达 ASD-B2 伺服驱动器的设备运维问答助手。提供两条链路：基于知识库检索的 **RAG 问答链**（Gradio 界面实际接入），以及基于工具调用的 **Agent**（独立脚本版本）。

## 功能

- **RAG 问答**：先结合历史对话改写检索查询，再从知识库召回 Top 4，按检索内容作答并标注参考来源；检索不足时明确说明“知识库未收录”，不编造。
- **工具调用 Agent**：三个只读工具——故障知识检索、设备参数台账查询、保养周期计算；由模型按问题类型自动选择调用。
- **多轮上下文**：对话历史传入检索改写与回答环节，支持追问。
- **参数台账**：CSV 台账逐行转成自然语言文档，按型号精确匹配。

## 目录结构

```
app.py                       Gradio 界面入口（懒加载 RAG 链、多轮对话、来源溯源）
src/
  rag_chain.py               RAG 问答链：查询改写 → 检索 → 约束式作答
  agent.py                   工具调用 Agent：三个工具 + 系统提示词
  vector_store.py            Chroma 向量库封装，本地 bge-small-zh 嵌入，失败退回 FakeEmbeddings
  data_process.py            CSV / JSON / PDF 三类数据处理与文本分块
data原始数据集/
  parameters设备参数台账CSV/device_parameters.csv   设备参数台账（入库）
  fault_records设备手册PDF/fault_cases.json         故障案例知识库（入库）
  fault_records设备手册PDF/*.pdf                     设备手册 PDF（不入库，需自备）
```

## 运行

1. 安装依赖：`pip install -r requirements.txt`
2. 复制 `.env.example` 为 `.env`，填写 `DEEPSEEK_API_KEY` 等配置。
3. 首次先构建向量库：运行 `src/vector_store.py`（检测到已有库则直接加载）。
4. 启动界面：`python app.py`，自动选取空闲端口，控制台输出访问地址。

## 数据与嵌入说明

- 台账 CSV、故障案例 JSON 已随仓库提供；设备手册 PDF 因版权与体积未入库，需自行放到 `data原始数据集/fault_records设备手册PDF/` 后再全量建库。
- 嵌入模型优先离线加载本地缓存的 `bge-small-zh-v1.5`；模型不可用时退回 384 维 FakeEmbeddings，仅保证链路可跑通，不代表检索语义质量。
- 分块参数：`chunk_size=600`，`chunk_overlap=80`。

## 技术说明与边界

- 演示级项目：无线上用户、未做并发压测、未上线部署。
- Agent 链路未挂入 Gradio 界面，需单独运行 `src/agent.py` 测试。
- 嵌入回退、PDF 解析回退均为兼容兜底方案，生产环境需替换为稳定语义模型与正式解析管线。
