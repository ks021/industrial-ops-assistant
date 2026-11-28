import json
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent


def resolve_existing_file(*candidate_paths):
    """优先返回项目中真实存在的文件路径，兼容中文目录和不同命名风格。"""
    for candidate in candidate_paths:
        path = Path(candidate)
        if path.exists():
            return path

        project_path = BASE_DIR / candidate
        if project_path.exists():
            return project_path

    return Path(candidate_paths[0])


def resolve_existing_dir(*candidate_paths):
    """优先返回项目中真实存在的目录路径。"""
    for candidate in candidate_paths:
        path = Path(candidate)
        if path.exists() and path.is_dir():
            return path

        project_path = BASE_DIR / candidate
        if project_path.exists() and project_path.is_dir():
            return project_path

    return Path(candidate_paths[0])


def process_structured_csv(csv_path):
    """
    处理结构化CSV数据：逐行转成自然语言描述，封装为Document
    :param csv_path: CSV文件路径
    :return: Document对象列表
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    document_list = []

    for _, row in df.iterrows():
        content = f"""设备型号：{row['device_model']}
额定功率：{row['rated_power']}
额定电流：{row['rated_current']}
配套电机型号：{row['matching_motor']}
建议保养周期：{row['maintenance_cycle']}
常见故障代码：{row['common_fault_codes']}"""

        doc = Document(
            page_content=content,
            metadata={
                "source": csv_path.name,
                "data_type": "device_parameter",
                "device_model": row['device_model'],
                "content_type": "structured"
            }
        )
        document_list.append(doc)

    print(f"✅ 结构化CSV处理完成，共生成 {len(document_list)} 条设备参数文档")
    return document_list


def process_semi_structured_json(json_path):
    """
    处理半结构化JSON故障记录：每条案例转成完整文本，封装为Document
    :param json_path: JSON文件路径
    :return: Document对象列表
    """
    json_path = Path(json_path)
    with open(json_path, 'r', encoding='utf-8') as f:
        cases = json.load(f)

    document_list = []

    for case in cases:
        steps_text = "\n".join([f"第{i+1}步：{step}" for i, step in enumerate(case['troubleshooting_steps'])])

        content = f"""故障设备：{case['device_model']}
故障代码：{case['fault_code']}
故障名称：{case['fault_name']}
故障现象：{case['fault_phenomenon']}
排查步骤：
{steps_text}
解决方案：{case['solution']}
故障分类：{case['cause_category']}"""

        doc = Document(
            page_content=content,
            metadata={
                "source": json_path.name,
                "data_type": "fault_case",
                "device_model": case['device_model'],
                "fault_code": case['fault_code'],
                "content_type": "semi_structured"
            }
        )
        document_list.append(doc)

    print(f"✅ 半结构化JSON处理完成，共生成 {len(document_list)} 条故障案例文档")
    return document_list


def parse_pdf_manual(pdf_path):
    """解析PDF手册，优先使用 unstructured，缺失时回退到 pypdf/fitz。"""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF文件不存在：{pdf_path}")

    try:
        from unstructured.partition.pdf import partition_pdf

        elements = partition_pdf(
            filename=str(pdf_path),
            strategy="fast",
            include_page_breaks=True,
            infer_table_structure=True,
        )

        documents = []
        current_text = ""
        current_page = 1

        for elem in elements:
            if getattr(elem, 'category', None) == 'PageBreak':
                if current_text.strip():
                    documents.append(Document(
                        page_content=current_text.strip(),
                        metadata={
                            "source": pdf_path.name,
                            "page": current_page,
                            "data_type": "equipment_manual",
                            "content_type": "unstructured"
                        }
                    ))
                current_text = ""
                current_page += 1
            else:
                current_text += str(elem) + "\n"

        if current_text.strip():
            documents.append(Document(
                page_content=current_text.strip(),
                metadata={
                    "source": pdf_path.name,
                    "page": current_page,
                    "data_type": "equipment_manual",
                    "content_type": "unstructured"
                }
            ))
        return documents

    except ModuleNotFoundError:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(pdf_path))
            documents = []
            for page_index, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(Document(
                        page_content=text.strip(),
                        metadata={
                            "source": pdf_path.name,
                            "page": page_index,
                            "data_type": "equipment_manual",
                            "content_type": "pdf_text"
                        }
                    ))
            return documents
        except ModuleNotFoundError:
            try:
                import fitz
                documents = []
                pdf_doc = fitz.open(str(pdf_path))
                for page_index in range(pdf_doc.page_count):
                    page = pdf_doc[page_index]
                    text = page.get_text("text")
                    if text.strip():
                        documents.append(Document(
                            page_content=text.strip(),
                            metadata={
                                "source": pdf_path.name,
                                "page": page_index + 1,
                                "data_type": "equipment_manual",
                                "content_type": "pdf_text"
                            }
                        ))
                pdf_doc.close()
                return documents
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "未安装 PDF 文本解析依赖，请执行：pip install unstructured-inference 或 pip install pypdf"
                ) from exc


def run_full_data_process():
    """
    全量数据处理总入口：三类数据全部处理、汇总、分块
    :return: 最终可入库的文档列表
    """
    all_docs = []

    pdf_dir = resolve_existing_dir(
        BASE_DIR / "data原始数据集" / "fault_records设备手册PDF",
        BASE_DIR / "data" / "fault_records",
        BASE_DIR / "data" / "manuals",
        BASE_DIR / "data原始数据集" / "manuals故障排查记录",
    )
    pdf_candidates = [
        pdf_dir / "ASDA-B2操作手册.pdf",
        pdf_dir / "ASDA-B2使用手册.pdf",
        pdf_dir / "西门子s7-1200手册.pdf",
        BASE_DIR / "data原始数据集" / "fault_records设备手册PDF" / "ASDA-B2操作手册.pdf",
        BASE_DIR / "data原始数据集" / "fault_records设备手册PDF" / "西门子s7-1200手册.pdf",
    ]
    pdf_path = resolve_existing_file(*pdf_candidates)

    csv_path = resolve_existing_file(
        BASE_DIR / "data原始数据集" / "parameters设备参数台账CSV" / "device_parameters.csv",
        BASE_DIR / "data" / "parameters" / "device_parameters.csv",
        "data/parameters/device_parameters.csv",
        "data原始数据集/parameters设备参数台账CSV/device_parameters.csv",
    )

    json_path = resolve_existing_file(
        BASE_DIR / "data原始数据集" / "fault_records设备手册PDF" / "fault_cases.json",
        BASE_DIR / "data原始数据集" / "manuals故障排查记录" / "fault_cases.json",
        BASE_DIR / "data" / "fault_records" / "fault_cases.json",
        "data/fault_records/fault_cases.json",
        "data原始数据集/fault_records设备手册PDF/fault_cases.json",
    )

    print("正在处理PDF手册...")
    pdf_docs = parse_pdf_manual(pdf_path)
    all_docs.extend(pdf_docs)

    print("正在处理结构化参数台账...")
    csv_docs = process_structured_csv(csv_path)
    all_docs.extend(csv_docs)

    print("正在处理半结构化故障案例...")
    json_docs = process_semi_structured_json(json_path)
    all_docs.extend(json_docs)

    print(f"\n📊 三类数据汇总完成，总计 {len(all_docs)} 条原始文档")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", " ", ""]
    )
    split_docs = text_splitter.split_documents(all_docs)
    print(f"✂️  分块完成，最终生成 {len(split_docs)} 个文本块")

    return split_docs


if __name__ == "__main__":
    final_docs = run_full_data_process()
    print("\n🔍 抽查第一条文档：")
    print(final_docs[0].page_content[:200])
    print("元数据：", final_docs[0].metadata)
