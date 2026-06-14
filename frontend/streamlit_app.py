"""Paper2Code-Agent — 编辑刊物风格的 Streamlit 前端。

整个界面走"学报/学术月刊"路线:
- 字体:Noto Serif SC 做标题、Noto Sans SC 做正文、JetBrains Mono 做代码。
- 配色:米黄底 + 墨黑字 + 暗红强调 + 灰蓝辅助,彻底替换 Streamlit 默认红。
- 排版:三栏结构(目录 / 主区 / 侧注),步骤用"第 01 期 / 02 期"编号。
- 全部文案中文。

底层逻辑(arXiv 抓取、PDF 解析、生成、评分)与 0.1.0 一致,不改
后端 API,也不改 schemas。仅替换 frontend 表现层。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make `app` importable when launched from any CWD.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Optional backend URL (保留 0.1.0 的 env 变量约定,不动)
BACKEND_URL = os.getenv("PAPER2CODE_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

import streamlit as st  # noqa: E402

from app.arxiv_fetcher import (  # noqa: E402
    ArxivDownloadError,
    ArxivInputError,
    download_arxiv_pdf,
    get_cached_pdf_path,
    normalize_arxiv_id,
)
from app.code_generator import generate_pytorch_project  # noqa: E402
from app.claude_code_runner import (  # noqa: E402
    is_claude_available,
    run_claude_code_on_project,
    write_claude_code_prompt,
)
from app.paper_extractor import (  # noqa: E402
    extract_paper_info_from_document,
    get_extractor,
)
from app.pdf_parser import (  # noqa: E402
    PDFParseError,
    extract_paper_document_from_pdf,
    extract_text_from_pdf,
)
from app.report_generator import write_reproduction_report  # noqa: E402
from app.schemas import DocumentSummary, PaperInfo  # noqa: E402
from app.utils import truncate  # noqa: E402


# ---------------------------------------------------------------------------
# 页面配置 + 编辑风 CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Paper2Code · 复现学报",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 编辑刊物风:米黄底 + 墨黑字 + 暗红强调 + 灰蓝辅助。
# 字体走 Google Fonts 中文 serif/sans + 等宽,首次加载会引入字体。
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;500;700;900&family=Noto+Sans+SC:wght@300;400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --paper-bg: #f5efe2;
    --paper-bg-2: #ece4d0;
    --ink: #1a1a1a;
    --ink-soft: #4a4a4a;
    --rule: #b8a97e;
    --rule-soft: #d6c9a3;
    --accent: #8b1e1e;
    --accent-soft: #b85a3a;
    --slate: #3d4f5f;
    --slate-soft: #6b7c8d;
    --good: #2f5d3a;
    --warn: #8a5a00;
    --bad: #8b1e1e;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--paper-bg) !important;
    color: var(--ink) !important;
    font-family: "Noto Sans SC", "Source Han Sans SC", system-ui, sans-serif !important;
}

/* 抹掉 Streamlit 默认在页面顶端留的那条白边 */
.stApp > header,
.stApp header,
header.stAppHeader,
[data-testid="stHeader"] {
    background-color: var(--paper-bg) !important;
    background: var(--paper-bg) !important;
    color: var(--ink) !important;
    border-bottom: 1px solid var(--rule-soft) !important;
}
[data-testid="stAppViewContainer"] {
    background-color: var(--paper-bg) !important;
    padding-top: 0 !important;
    margin-top: 0 !important;
}
[data-testid="stAppViewContainer"] > .main,
section.main,
.main > div,
.block-container {
    background-color: var(--paper-bg) !important;
    padding-top: 1.2rem !important;
    margin-top: 0 !important;
}
/* 顶端那条"deploy/工具条"占位区,有时会撑出一段空白 */
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stStatusWidget"] { background: var(--paper-bg) !important; }

/* Streamlit 1.5x 之后多了一个常驻 stAppHeader,默认白底,这里强制染米黄 */
.stAppHeader { background: var(--paper-bg) !important; }

/* 隐藏 Streamlit 默认 chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header [data-testid="stToolbar"] { visibility: hidden; }

/* 顶部 banner(学报刊头) */
.p2c-masthead {
    border-top: 4px double var(--ink);
    border-bottom: 1px solid var(--ink);
    padding: 1.4rem 0 0.9rem 0;
    margin-bottom: 1.4rem;
    text-align: center;
    animation: p2c-fade 0.7s ease-out;
}
.p2c-masthead .kicker {
    font-family: "Noto Serif SC", serif;
    font-size: 0.78rem;
    letter-spacing: 0.42em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.4rem;
}
.p2c-masthead h1 {
    font-family: "Noto Serif SC", serif;
    font-weight: 900;
    font-size: 2.6rem;
    line-height: 1.15;
    margin: 0;
    color: var(--ink);
    letter-spacing: 0.04em;
}
.p2c-masthead h1 em {
    font-style: normal;
    color: var(--accent);
}
.p2c-masthead .subtitle {
    font-family: "Noto Serif SC", serif;
    font-style: italic;
    color: var(--ink-soft);
    margin-top: 0.45rem;
    font-size: 0.96rem;
}
.p2c-masthead .meta {
    display: flex;
    justify-content: center;
    gap: 1.6rem;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.72rem;
    color: var(--slate);
    margin-top: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.p2c-masthead .meta span { white-space: nowrap; }

/* 卷首语引文 */
.p2c-lede {
    font-family: "Noto Serif SC", serif;
    font-size: 1.06rem;
    line-height: 1.75;
    color: var(--ink);
    border-left: 3px solid var(--accent);
    padding: 0.3rem 0 0.3rem 1rem;
    margin: 0 0 1.6rem 0;
}

/* 章节标题(章/期 编号) */
.p2c-section {
    display: flex;
    align-items: baseline;
    gap: 0.8rem;
    border-bottom: 2px solid var(--ink);
    padding-bottom: 0.35rem;
    margin: 1.8rem 0 1.0rem 0;
}
.p2c-section .num {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.78rem;
    color: var(--accent);
    letter-spacing: 0.18em;
}
.p2c-section h2 {
    font-family: "Noto Serif SC", serif;
    font-weight: 700;
    font-size: 1.45rem;
    margin: 0;
    color: var(--ink);
}
.p2c-section .rule {
    flex: 1;
    height: 1px;
    background: var(--rule-soft);
}
.p2c-section .en {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.7rem;
    color: var(--slate-soft);
    letter-spacing: 0.14em;
}

/* 步骤卡(01 / 02 / 03 学报期号) */
.p2c-step {
    border: 1px solid var(--rule);
    background: rgba(255, 255, 255, 0.35);
    padding: 0.9rem 1.0rem;
    margin-bottom: 0.9rem;
    position: relative;
}
.p2c-step .step-num {
    font-family: "Noto Serif SC", serif;
    font-weight: 900;
    font-size: 1.5rem;
    color: var(--accent);
    line-height: 1;
    margin-bottom: 0.2rem;
}
.p2c-step .step-title {
    font-family: "Noto Serif SC", serif;
    font-weight: 700;
    font-size: 1.08rem;
    margin: 0 0 0.4rem 0;
    color: var(--ink);
}
.p2c-step .step-hint {
    font-size: 0.85rem;
    color: var(--ink-soft);
    line-height: 1.6;
}

/* 评分卡 */
.p2c-score-card {
    border: 2px solid var(--ink);
    background: var(--paper-bg-2);
    padding: 1.0rem 1.2rem;
    margin: 0.6rem 0;
    text-align: center;
}
.p2c-score-card .label {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--slate);
}
.p2c-score-card .value {
    font-family: "Noto Serif SC", serif;
    font-weight: 900;
    font-size: 2.8rem;
    line-height: 1.0;
    color: var(--accent);
    margin: 0.2rem 0;
}
.p2c-score-card .suffix {
    font-family: "Noto Sans SC", sans-serif;
    font-size: 0.82rem;
    color: var(--ink-soft);
}

.p2c-grade-A { color: var(--good) !important; }
.p2c-grade-B { color: var(--slate) !important; }
.p2c-grade-C { color: var(--warn) !important; }
.p2c-grade-D { color: var(--bad) !important; }

/* 引文块(报告/JSON) */
.p2c-quote {
    border-left: 3px solid var(--rule);
    background: rgba(255, 255, 255, 0.4);
    padding: 0.8rem 1.0rem;
    font-family: "Noto Serif SC", serif;
    font-style: italic;
    color: var(--ink-soft);
    line-height: 1.7;
    font-size: 0.95rem;
}

/* 状态条 */
.p2c-status {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.78rem;
    padding: 0.3rem 0.7rem;
    border: 1px solid var(--rule);
    background: var(--paper-bg-2);
    color: var(--ink-soft);
    display: inline-block;
    letter-spacing: 0.05em;
}
.p2c-status.good { color: var(--good); border-color: var(--good); }
.p2c-status.warn { color: var(--warn); border-color: var(--warn); }
.p2c-status.bad  { color: var(--bad);  border-color: var(--bad); }

/* 工具条(按钮 + 文件上传) */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.5) !important;
    border: 1.5px dashed var(--rule) !important;
}
[data-testid="stFileUploaderDropzone"] * { color: var(--ink) !important; }

.stButton > button {
    font-family: "Noto Serif SC", serif !important;
    font-weight: 700 !important;
    background: var(--ink) !important;
    color: var(--paper-bg) !important;
    border: 1px solid var(--ink) !important;
    border-radius: 0 !important;
    padding: 0.55rem 1.2rem !important;
    letter-spacing: 0.06em !important;
    transition: background 0.15s, color 0.15s;
}
.stButton > button:hover {
    background: var(--accent) !important;
    color: var(--paper-bg) !important;
    border-color: var(--accent) !important;
}
.stButton > button:disabled {
    background: var(--paper-bg-2) !important;
    color: var(--slate-soft) !important;
    border-color: var(--rule-soft) !important;
}
.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    color: var(--paper-bg) !important;
    border-color: var(--accent) !important;
}
.stButton > button[kind="primary"]:hover {
    background: var(--ink) !important;
    border-color: var(--ink) !important;
}

/* 输入框 */
.stTextInput input, .stNumberInput input {
    background: rgba(255, 255, 255, 0.6) !important;
    border: 1px solid var(--rule) !important;
    border-radius: 0 !important;
    color: var(--ink) !important;
    font-family: "JetBrains Mono", monospace !important;
}
.stTextInput label, .stNumberInput label, .stCheckbox label {
    font-family: "Noto Serif SC", serif !important;
    color: var(--ink) !important;
    font-weight: 500 !important;
}

/* 复选框 */
.stCheckbox { color: var(--ink) !important; }

/* selectbox */
.stSelectbox div[data-baseweb="select"] {
    background: rgba(255, 255, 255, 0.6) !important;
    border-radius: 0 !important;
    border-color: var(--rule) !important;
}

/* 表格 */
[data-testid="stTable"] table {
    border: 1px solid var(--ink) !important;
    background: rgba(255, 255, 255, 0.5) !important;
    font-family: "Noto Sans SC", sans-serif !important;
}
[data-testid="stTable"] th {
    background: var(--ink) !important;
    color: var(--paper-bg) !important;
    font-family: "Noto Serif SC", serif !important;
    font-weight: 700 !important;
    text-align: left !important;
    border: 1px solid var(--ink) !important;
}
[data-testid="stTable"] td {
    border: 1px solid var(--rule-soft) !important;
    color: var(--ink) !important;
}

/* 展开器 */
[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.4) !important;
    border: 1px solid var(--rule) !important;
    border-radius: 0 !important;
}
[data-testid="stExpander"] summary {
    font-family: "Noto Serif SC", serif !important;
    color: var(--ink) !important;
    font-weight: 700 !important;
}

/* sidebar */
[data-testid="stSidebar"] {
    background-color: #ede5d2 !important;
    border-right: 1px solid var(--rule) !important;
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: var(--ink) !important;
    font-family: "Noto Serif SC", serif !important;
}
[data-testid="stSidebar"] .stMarkdown { color: var(--ink-soft) !important; }

/* 提示框 */
.stAlert {
    border-radius: 0 !important;
    border-left-width: 3px !important;
    font-family: "Noto Sans SC", sans-serif !important;
}

/* 底部 colophon(版权页) */
.p2c-colophon {
    margin-top: 2.4rem;
    padding-top: 1.0rem;
    border-top: 4px double var(--ink);
    font-family: "Noto Serif SC", serif;
    font-size: 0.82rem;
    color: var(--ink-soft);
    line-height: 1.7;
}
.p2c-colophon .grid {
    display: grid;
    grid-template-columns: 2fr 1fr 1fr;
    gap: 1.4rem;
    margin-top: 0.6rem;
}
.p2c-colophon h4 {
    font-family: "JetBrains Mono", monospace;
    font-size: 0.7rem;
    color: var(--accent);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin: 0 0 0.3rem 0;
    font-weight: 700;
}
.p2c-colophon code {
    font-family: "JetBrains Mono", monospace;
    background: rgba(0, 0, 0, 0.06);
    padding: 0 0.25rem;
    font-size: 0.78rem;
}

/* JSON 容器 */
.stJson {
    background: rgba(255, 255, 255, 0.45) !important;
    border: 1px solid var(--rule-soft) !important;
    border-radius: 0 !important;
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.78rem !important;
}

/* 滚动条 */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--paper-bg-2); }
::-webkit-scrollbar-thumb { background: var(--rule); }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* 淡入 */
@keyframes p2c-fade {
    from { opacity: 0; transform: translateY(-4px); }
    to   { opacity: 1; transform: translateY(0); }
}
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 顶部 banner(学报刊头)
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="p2c-masthead">
        <div class="kicker">PAPER&nbsp;·&nbsp;TO&nbsp;·&nbsp;CODE &nbsp;|&nbsp; 复 现 学 报</div>
        <h1>把一篇论文,折成<em>可运行</em>的 PyTorch 骨架</h1>
        <div class="subtitle">第 0.1.0 期 · 论文复现辅助 · 离线优先</div>
        <div class="meta">
            <span>本期栏目:论文解析 / 代码生成 / 评分 / Claude Code 接力</span>
            <span>·</span>
            <span>默认:Mock 抽取器 · Toy 数据集</span>
            <span>·</span>
            <span>License · MIT</span>
        </div>
    </div>

    <div class="p2c-lede">
        本学报介绍 Paper2Code-Agent:从 PDF 或 arXiv 出发,把一篇 AI 论文解析为
        结构化 <code>PaperInfo</code>,再生成可运行的 PyTorch 复现骨架,最后给出一份七维度的
        <strong>复现质量分</strong>。全流程默认<strong>离线</strong>,LLM / Claude Code /
        HuggingFace 真实调用均为<strong>显式 opt-in</strong>。本期为开源首版,内容仅供参考。
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 侧栏(本期刊号 / 配置)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 本期刊号")
    st.markdown(
        "<div class='p2c-status'>2026 · Vol.0 · Issue 1.0</div>",
        unsafe_allow_html=True,
    )
    st.markdown("")

    st.markdown("### 配置")
    extractor_name = st.selectbox(
        "抽取器(Extractor)",
        options=["mock"],
        index=0,
        help="MVP 仅内置离线规则抽取器。可自行实现 BasePaperExtractor 接入真实 LLM。",
    )
    use_section_aware = st.checkbox(
        "启用章节感知解析",
        value=False,
        help="先把 PDF 拆为 title / abstract / sections / 超参数,再喂给抽取器。",
    )

    st.markdown("---")
    st.markdown("### 引用规范")
    st.caption(
        "本学报使用 MIT 协议;若在论文 / 课程报告 / 简历中引用本工具,建议注明版本号 0.1.0 与仓库地址。"
    )
    st.markdown(
        f"<div class='p2c-status'>BACKEND_URL = <code>{BACKEND_URL}</code></div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 已知限制")
    st.caption(
        "• MVP 仅面向 NLP 文本分类(TextCNN / BiLSTM / Transformer / BERT-fallback)\n\n"
        "• 复现分是结构化启发式,非指标对比\n\n"
        "• 无 OCR · 表格抽取为启发式\n\n"
        "• MRPC 等 pair-input 数据集仅部分支持"
    )


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _section(num: str, title: str, en: str) -> None:
    """渲染一个带"期号"的章节标题。"""
    st.markdown(
        f"""
        <div class="p2c-section">
            <span class="num">第 {num} 期</span>
            <h2>{title}</h2>
            <span class="rule"></span>
            <span class="en">{en}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _step(num: str, title: str, hint: str) -> None:
    """渲染一个"期号 + 标题 + 提示"的步骤卡。"""
    st.markdown(
        f"""
        <div class="p2c-step">
            <div class="step-num">No.{num}</div>
            <div class="step-title">{title}</div>
            <div class="step-hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_document_summary(document) -> None:
    with st.expander("📄 章节解析器摘要(Section-aware)"):
        st.markdown(f"**标题:** `{document.title}`")
        if document.abstract:
            preview = document.abstract[:500]
            tail = "…" if len(document.abstract) > 500 else ""
            st.markdown(f"**摘要预览:** {preview}{tail}")
        else:
            st.markdown("**摘要预览:** _无_")
        st.markdown(f"**章节数:** {len(document.sections)}")
        if document.sections:
            for s in document.sections:
                st.markdown(f"- `{s.name}` (p.{s.start_page}–p.{s.end_page})")
        st.markdown(f"**表格数:** {len(document.tables)}")
        st.markdown(
            f"**候选超参数数:** {len(document.candidate_hyperparameters)}"
        )
        if document.candidate_hyperparameters:
            st.json([h.model_dump() for h in document.candidate_hyperparameters])
        if document.warnings:
            st.warning("解析器警告: " + " | ".join(document.warnings))


def _parse_pdf_to_paper_info(pdf_path: str, section_aware: bool):
    if section_aware:
        document = extract_paper_document_from_pdf(str(pdf_path))
        ext = get_extractor(extractor_name)
        paper_info = ext.extract_from_document(document)
        return paper_info, document
    text = extract_text_from_pdf(str(pdf_path))
    ext = get_extractor(extractor_name)
    paper_info = ext.extract(truncate(text, max_chars=12000))
    return paper_info, None


# ---------------------------------------------------------------------------
# 第一期:PDF 上传
# ---------------------------------------------------------------------------

_section("01", "上传论文 PDF", "UPLOAD")

uploaded = st.file_uploader(
    "拖入或选择 PDF 论文(200MB 以内)",
    type=["pdf"],
    help="支持任意带文本层的 AI 论文 PDF。扫描件无 OCR,效果有限。",
)

if uploaded is not None:
    _step(
        "01",
        "解析论文",
        "把 PDF 拆为 title / abstract / sections / 超参数,再抽取为结构化 PaperInfo。",
    )
    _step(
        "02",
        "生成 PyTorch 骨架",
        "在 generated_projects/ 下生成 TextCNN / BiLSTM / Transformer / BERT-fallback 之一,含训练、评估、烟囱测试。",
    )

    paper_info: PaperInfo | None = None
    c1, c2 = st.columns(2)
    with c1:
        if st.button("① 解析论文", key="btn_parse", type="primary"):
            try:
                tmp_pdf = Path(".") / f"_uploaded_{uploaded.name}"
                tmp_pdf.write_bytes(uploaded.getvalue())
                if use_section_aware:
                    document = extract_paper_document_from_pdf(str(tmp_pdf))
                    ext = get_extractor(extractor_name)
                    paper_info = ext.extract_from_document(document)
                    st.session_state["uploaded_document"] = document
                    st.session_state["raw_text"] = document.raw_text
                else:
                    text = extract_text_from_pdf(str(tmp_pdf))
                    st.session_state["raw_text"] = text
                    ext = get_extractor(extractor_name)
                    paper_info = ext.extract(truncate(text, max_chars=12000))
                    st.session_state.pop("uploaded_document", None)
                st.session_state["paper_info"] = paper_info
                st.success(
                    f"识别到模型:{paper_info.model_name},任务:{paper_info.task_type}。"
                )
            except PDFParseError as exc:
                st.error(f"PDF 解析失败:{exc}")
            except Exception as exc:  # pragma: no cover - UI
                st.error(f"解析出错:{exc}")
            finally:
                if tmp_pdf.exists():
                    tmp_pdf.unlink(missing_ok=True)

    paper_info = st.session_state.get("paper_info")

    with c2:
        if st.button(
            "② 生成 PyTorch 骨架",
            key="btn_gen",
            disabled=paper_info is None,
        ):
            try:
                project = generate_pytorch_project(paper_info)
                write_reproduction_report(paper_info, project)
                st.session_state["project_info"] = project
                st.success(f"已生成项目:{project.output_dir}")
                from app.dataset_registry import match_dataset_spec

                spec = match_dataset_spec(paper_info.dataset)
                if spec is not None:
                    st.info(
                        f"默认走 toy 数据集。检测到支持的数据集({spec.canonical_name});"
                        f"可在 configs/default.yaml 中开启 HuggingFace 模式并 `pip install datasets`。"
                    )
                else:
                    st.info(
                        "默认走 toy 数据集。若后续加入支持的数据集,"
                        "可在 configs/default.yaml 中开启 HuggingFace 模式。"
                    )
            except Exception as exc:  # pragma: no cover - UI
                st.error(f"生成失败:{exc}")

    if paper_info is not None:
        st.markdown(
            "<div class='p2c-quote'>已抽取的 PaperInfo · 摘自原文</div>",
            unsafe_allow_html=True,
        )
        st.json(paper_info.model_dump())
        uploaded_doc = st.session_state.get("uploaded_document")
        if uploaded_doc is not None:
            _render_document_summary(uploaded_doc)

    # ---- 生成项目后才有的下游区 ----
    project_info = st.session_state.get("project_info")
    if project_info is not None:
        _section("02", "已生成项目", "GENERATED")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f"""
                <div class="p2c-score-card">
                    <div class="label">项目根目录</div>
                    <div class="value" style="font-size:1.1rem;line-height:1.2;word-break:break-all;">
                        {project_info.output_dir}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="p2c-score-card">
                    <div class="label">报告路径</div>
                    <div class="value" style="font-size:0.9rem;line-height:1.2;word-break:break-all;">
                        {project_info.report_path}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f"""
                <div class="p2c-score-card">
                    <div class="label">烟囱测试</div>
                    <div class="value" style="font-size:0.9rem;line-height:1.2;word-break:break-all;">
                        {project_info.smoke_test_command}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("**生成的文件清单:**")
        for f in project_info.files_created:
            st.markdown(f"- `{f}`")

        with st.expander("📜 查看复现报告(Markdown)"):
            report_path = Path(project_info.report_path)
            if report_path.exists():
                st.markdown(report_path.read_text(encoding="utf-8"))
            else:
                st.info("报告尚未生成。")

        # ---- Claude Code runner ----
        _section("03", "Claude Code 接力", "CLAUDE CODE")
        st.markdown(
            "<div class='p2c-quote'>把上面这份骨架交给本地 Claude Code 进一步修复 / 补全。"
            "默认只写 prompt 文件,需显式开启 auto_run 才会真跑 CLI。</div>",
            unsafe_allow_html=True,
        )

        claude_ok = is_claude_available()
        status = (
            f"<span class='p2c-status good'>✓ 本机已检测到 claude CLI</span>"
            if claude_ok
            else f"<span class='p2c-status warn'>⚠ 未检测到 claude CLI · 仅可生成 prompt</span>"
        )
        st.markdown(status, unsafe_allow_html=True)
        st.markdown(f"**项目目录:** `{project_info.output_dir}`")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("准备 Claude Code prompt", key="btn_prep_cc"):
                try:
                    prompt_path = write_claude_code_prompt(project_info.output_dir)
                    st.session_state["cc_prompt_path"] = prompt_path
                    st.success(f"Prompt 已写入:{prompt_path}")
                except Exception as exc:  # pragma: no cover - UI
                    st.error(f"准备失败:{exc}")
        with c2:
            if st.button(
                "在项目上运行 Claude Code",
                key="btn_run_cc",
                disabled=not claude_ok,
            ):
                try:
                    result = run_claude_code_on_project(
                        project_info.output_dir,
                        auto_run=True,
                    )
                    st.session_state["cc_run_result"] = result
                    if result.success:
                        st.success(result.message)
                    else:
                        st.error(result.message)
                except Exception as exc:  # pragma: no cover - UI
                    st.error(f"运行失败:{exc}")

        prompt_path = st.session_state.get("cc_prompt_path")
        if prompt_path:
            st.markdown(f"**Prompt 文件:** `{prompt_path}`")
            try:
                st.download_button(
                    "下载 prompt",
                    data=Path(prompt_path).read_text(encoding="utf-8"),
                    file_name="claude_code_reproduce.md",
                    mime="text/markdown",
                )
            except Exception:  # pragma: no cover - UI
                pass

        run_result = st.session_state.get("cc_run_result")
        if run_result is not None:
            st.markdown(f"**已执行:** `{run_result.executed}`")
            st.markdown(f"**成功:** `{run_result.success}`")
            if run_result.log_path:
                st.markdown(f"**运行日志:** `{run_result.log_path}`")
            if run_result.message:
                st.info(run_result.message)

        # ---- Reproduction Quality Evaluation ----
        _section("04", "复现质量评分", "EVALUATION")
        st.caption(
            "七维度离线评估:项目结构 / PaperInfo 覆盖 / 代码组件 / 架构对齐 / "
            "数据集适配 / 运行烟囱 / 就绪度。无网络,无 LLM,无真实 HuggingFace 下载。"
        )

        eval_col1, eval_col2, eval_col3, eval_col4 = st.columns(4)
        with eval_col1:
            run_tests_chk = st.checkbox("运行烟囱测试", value=True, key="eval_run_tests")
        with eval_col2:
            run_train_chk = st.checkbox("运行 train.py", value=True, key="eval_run_train")
        with eval_col3:
            run_eval_chk = st.checkbox("运行 evaluate.py", value=True, key="eval_run_eval")
        with eval_col4:
            timeout_s = st.number_input(
                "单命令超时(秒)",
                min_value=10,
                max_value=600,
                value=120,
                step=10,
                key="eval_timeout",
            )

        if st.button("开始评分", key="btn_score", type="primary"):
            try:
                from app.reproduction_evaluator import evaluate_reproduction_project

                with st.spinner("正在评估项目..."):
                    score = evaluate_reproduction_project(
                        project_dir=project_info.output_dir,
                        run_tests=run_tests_chk,
                        run_train=run_train_chk,
                        run_evaluate=run_eval_chk,
                        timeout_seconds=int(timeout_s),
                    )
                st.session_state["repro_score"] = score
                st.success(f"总分 {score.total_score:.2f} · 等级 {score.grade}。")
            except Exception as exc:  # pragma: no cover - UI
                st.error(f"评分失败:{exc}")

        score = st.session_state.get("repro_score")
        if score is not None:
            grade_cls = f"p2c-grade-{score.grade}" if score.grade in "ABCD" else ""
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown(
                    f"""
                    <div class="p2c-score-card">
                        <div class="label">总分 / Total</div>
                        <div class="value">{score.total_score:.2f}</div>
                        <div class="suffix">满分 1.00</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with g2:
                st.markdown(
                    f"""
                    <div class="p2c-score-card">
                        <div class="label">等级 / Grade</div>
                        <div class="value {grade_cls}">{score.grade}</div>
                        <div class="suffix">A ≥ 0.85 · B ≥ 0.70 · C ≥ 0.55</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with g3:
                st.markdown(
                    f"""
                    <div class="p2c-score-card">
                        <div class="label">维度 / Dimensions</div>
                        <div class="value">{len(score.items)}</div>
                        <div class="suffix">7 维加权</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"**项目:** `{score.project_dir}`  ·  "
                f"**生成于:** `{score.generated_at}`"
            )
            st.markdown(score.summary)

            st.markdown("**各维度明细**")
            dim_rows = [
                {
                    "维度 (dimension)": it.name,
                    "分 (score)": round(it.score, 3),
                    "权重 (weight)": it.weight,
                    "加权 (weighted)": round(it.score * it.weight, 3),
                    "通过 (passed)": "✓" if it.passed else "✗",
                }
                for it in score.items
            ]
            st.table(dim_rows)

            with st.expander("🔍 各维度证据"):
                for it in score.items:
                    st.markdown(
                        f"`{it.name}` = {it.score:.2f} / {it.max_score:.2f}"
                    )
                    for e in it.evidence:
                        st.markdown(f"- {e}")
                    if it.warnings:
                        for w in it.warnings:
                            st.markdown(f"- _注意_: {w}")

            if score.recommendations:
                st.markdown("**改进建议**")
                for r in score.recommendations:
                    st.markdown(f"- {r}")

            if score.score_json_path:
                st.markdown(f"**评分 JSON:** `{score.score_json_path}`")
            if score.score_markdown_path:
                st.markdown(f"**评分 Markdown:** `{score.score_markdown_path}`")
                try:
                    st.download_button(
                        "下载评分报告",
                        data=Path(score.score_markdown_path).read_text(encoding="utf-8"),
                        file_name="reproduction_score.md",
                        mime="text/markdown",
                        key="dl_score_md",
                    )
                except Exception:  # pragma: no cover - UI
                    pass
else:
    st.info("📌 上传一份 PDF 即可开始。")

# ---------------------------------------------------------------------------
# 第二期:arXiv
# ---------------------------------------------------------------------------

st.markdown("---")
_section("05", "arXiv 论文直送", "ARXIV")
st.caption(
    "粘贴 arXiv id 或 URL,PDF 自动落盘缓存(再次使用不重下)。"
    "需要联网时,本服务只接受 arxiv.org / export.arxiv.org 两个域名,单文件 20 MiB 上限。"
)

arx_col1, arx_col2 = st.columns([3, 1])
with arx_col1:
    arxiv_input = st.text_input(
        "arXiv id 或 URL",
        value=st.session_state.get("arxiv_input", ""),
        placeholder="例如 2310.06825  /  arXiv:2310.06825  /  https://arxiv.org/abs/2310.06825",
        key="arxiv_input",
    )
with arx_col2:
    force_dl = st.checkbox("强制重下", value=False, key="force_dl")

btn_col1, btn_col2 = st.columns(2)
with btn_col1:
    if st.button("下载 PDF", key="btn_arxiv_dl"):
        try:
            arxiv_id = normalize_arxiv_id(arxiv_input)
            cached_path = None
            cached = False
            existing = get_cached_pdf_path(arxiv_id)
            if existing.is_file() and not force_dl:
                cached = True
                cached_path = existing
            else:
                cached_path = download_arxiv_pdf(arxiv_id, force=force_dl)
            st.session_state["arxiv_id"] = arxiv_id
            st.session_state["arxiv_pdf_path"] = str(cached_path)
            st.session_state["arxiv_cached"] = cached
            st.success(
                f"{'命中缓存' if cached else '已下载'} → {cached_path}"
            )
        except ArxivInputError as exc:
            st.error(f"arXiv 输入非法:{exc}")
        except ArxivDownloadError as exc:
            st.error(f"下载失败:{exc}")
        except Exception as exc:  # pragma: no cover - UI
            st.error(f"出错了:{exc}")

with btn_col2:
    if st.button("一键 arXiv → 代码", key="btn_arxiv_run", type="primary"):
        try:
            arxiv_id = normalize_arxiv_id(arxiv_input)
            pdf_path = download_arxiv_pdf(arxiv_id, force=force_dl)
            paper_info_arx, document = _parse_pdf_to_paper_info(
                str(pdf_path), section_aware=use_section_aware
            )
            project = generate_pytorch_project(paper_info_arx)
            if use_section_aware and document is not None:
                summary = DocumentSummary(
                    title=document.title,
                    abstract_preview=(document.abstract or "")[:500] or None,
                    section_names=[s.name for s in document.sections],
                    table_count=len(document.tables),
                    hyperparameter_count=len(document.candidate_hyperparameters),
                    parser_mode="section-aware",
                    warnings=list(document.warnings),
                )
                write_reproduction_report(
                    paper_info_arx,
                    project,
                    parser_mode="section-aware",
                    document_summary={
                        "title": summary.title,
                        "abstract_preview": summary.abstract_preview,
                        "section_names": list(summary.section_names),
                        "table_count": summary.table_count,
                        "hyperparameters": [
                            h.model_dump()
                            for h in document.candidate_hyperparameters
                        ],
                        "warnings": list(summary.warnings),
                    },
                )
                st.session_state["arxiv_document"] = document
            else:
                write_reproduction_report(paper_info_arx, project)
            st.session_state["paper_info"] = paper_info_arx
            st.session_state["project_info"] = project
            st.session_state["arxiv_id"] = arxiv_id
            st.session_state["arxiv_pdf_path"] = str(pdf_path)
            st.session_state["arxiv_cached"] = False
            st.success(
                f"已为 arXiv:{arxiv_id} 生成项目:{project.output_dir}"
            )
            from app.dataset_registry import match_dataset_spec

            spec = match_dataset_spec(paper_info_arx.dataset)
            if spec is not None:
                st.info(
                    f"默认 toy 数据集。检测到支持的数据集({spec.canonical_name}),"
                    f"可在 configs/default.yaml 中开启 HuggingFace 模式并 `pip install datasets`。"
                )
            else:
                st.info(
                    "默认 toy 数据集。后续若加入支持的数据集,可在 configs/default.yaml 中开启 HuggingFace 模式。"
                )
        except ArxivInputError as exc:
            st.error(f"arXiv 输入非法:{exc}")
        except ArxivDownloadError as exc:
            st.error(f"下载失败:{exc}")
        except PDFParseError as exc:
            st.error(f"PDF 解析失败:{exc}")
        except Exception as exc:  # pragma: no cover - UI
            st.error(f"出错了:{exc}")

if st.session_state.get("arxiv_id"):
    st.markdown(
        f"""
        <div class="p2c-quote">
            arXiv id: <code>{st.session_state['arxiv_id']}</code><br/>
            缓存路径: <code>{st.session_state.get('arxiv_pdf_path','')}</code><br/>
            命中缓存: <code>{st.session_state.get('arxiv_cached', False)}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )
    arxiv_doc = st.session_state.get("arxiv_document")
    if arxiv_doc is not None:
        _render_document_summary(arxiv_doc)


# ---------------------------------------------------------------------------
# 底部 colophon(版权页)
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="p2c-colophon">
        <div class="grid">
            <div>
                <h4>本期卷首</h4>
                本学报由 <code>scripts/streamlit_app.py</code> 编排,
                内容由 <code>app.pdf_parser · app.paper_extractor · app.code_generator
                · app.reproduction_evaluator · app.claude_code_runner</code> 共同提供。
                所有计算默认在本地完成,不向第三方发送论文内容。
            </div>
            <div>
                <h4>版本</h4>
                <code>Paper2Code-Agent v0.1.0</code><br/>
                <code>Paper2Code · 复现学报</code><br/>
                发布日期:2026-06-14
            </div>
            <div>
                <h4>许可</h4>
                MIT License<br/>
                <code>Copyright (c) 2026 Alex Walker</code><br/>
                全文内容仅供学术与教学使用
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
