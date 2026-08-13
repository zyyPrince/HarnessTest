"""Deep Agents 基础服务：基于 deepagents + langchain-deepseek 构建。

用法:
    # 1) 启动 HTTP 服务（FastAPI）
    python agent_service.py --serve --port 8000

    # 2) 单次问答（自测）
    python agent_service.py --ask "1+1 等于几？"

    # 3) 交互式对话
    python agent_service.py --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import requests
from dotenv import load_dotenv
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend

load_dotenv()

DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")  # 从 .env 读取，不硬编码
DEFAULT_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# 本地文件系统根目录（可用 AGENT_FS_ROOT 环境变量覆盖，默认项目空间根目录）
FS_ROOT = os.getenv("AGENT_FS_ROOT") or str(pathlib.Path(__file__).resolve().parent.parent)

# CRM API 配置（见 CRM-API 说明文档）
CRM_API_BASE = os.getenv("CRM_API_BASE", "https://aipm123.com")
CRM_API_KEY = os.getenv("CRM_API_KEY", "")

# Skill 支持：逗号分隔的 skill 源目录（相对 FS_ROOT 的 POSIX 路径，如 "/skills"）
SKILL_SOURCES = [s.strip() for s in os.getenv("AGENT_SKILL_SOURCES", "").split(",") if s.strip()]

# ===== 持久化记忆：SQLite 对话历史(checkpointer) + 键值存储(store) =====
# 存储文件：deepagents/.agent_state.db（可用 AGENT_STATE_DB 覆盖）
STATE_DB = os.getenv("AGENT_STATE_DB") or str(pathlib.Path(__file__).resolve().parent / ".agent_state.db")
_MEMORY_CONN = None
_MEMORY_CHECKPOINTER = None
_MEMORY_STORE = None


def _ensure_memory_backends():
    """懒初始化 SQLite 持久化后端（连接跨线程共享，线程安全）。"""
    global _MEMORY_CONN, _MEMORY_CHECKPOINTER, _MEMORY_STORE
    if _MEMORY_CHECKPOINTER is not None:
        return _MEMORY_CHECKPOINTER, _MEMORY_STORE
    import sqlite3
    _MEMORY_CONN = sqlite3.connect(STATE_DB, check_same_thread=False)
    _MEMORY_CHECKPOINTER = SqliteSaver(_MEMORY_CONN)
    _MEMORY_STORE = SqliteStore(_MEMORY_CONN)
    return _MEMORY_CHECKPOINTER, _MEMORY_STORE


# 工具输出/参数的最大展示长度
_MAX_OUTPUT = 500
_MAX_ARGS = 200


class ToolGuardMiddleware(AgentMiddleware):
    """工具安全护栏：禁止创建/删除文件，读取放行，修改由 interrupt_on 审批。"""

    FORBIDDEN = {
        "write_file": "禁止创建文件：当前环境不允许创建新文件",
        "delete": "禁止删除文件：当前环境不允许删除文件",
    }

    def wrap_tool_call(self, request, handler):  # noqa: ANN001
        tc = request.tool_call
        name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
        if name in self.FORBIDDEN:
            tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
            return ToolMessage(content=self.FORBIDDEN[name], name=name, tool_call_id=tc_id, status="error")
        return handler(request)


@tool
def crm_leads_read(
    limit: int = 20,
    offset: int = 0,
    source: str | None = None,
    name: str | None = None,
) -> str:
    """CRM 线索读取：通过 CRM API 读取销售线索(Leads)信息。

    当用户询问线索、销售线索、leads、客户来源等 CRM 数据时调用此工具。

    Args:
        limit: 返回条数，默认 20。
        offset: 偏移量，默认 0，用于分页。
        source: 按来源筛选（例如 "网站咨询"）。
        name: 按姓名精确筛选（例如 "张三"）。
    """
    params = {"limit": limit, "offset": offset}
    if source:
        params["source"] = source
    if name:
        params["name"] = name

    headers = {}
    if CRM_API_KEY:
        headers["Authorization"] = f"Bearer {CRM_API_KEY}"

    try:
        resp = requests.get(f"{CRM_API_BASE}/api/leads", params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        # 精简返回：截断沟通记录等长字段，避免撑爆上下文
        for item in data:
            for key in ("Communication Records", "communication_records"):
                if isinstance(item.get(key), str) and len(item[key]) > 200:
                    item[key] = item[key][:200] + "…"
        text = json.dumps(data, ensure_ascii=False)
        return text if len(text) <= 8000 else text[:8000] + "…(已截断)"
    except Exception as exc:  # noqa: BLE001
        return f"CRM 线索读取失败: {exc}"


# ===== Todo / Planning：自定义任务计划机制 =====
# 同一任务（content）只保留一条，状态可多次切换
# 每次问答开始时重置（run_ask 内），前端按 content 合并展示
_TODO_MANAGER: dict[str, str] = {}  # content -> status(pending/in_progress/completed)


def reset_todos() -> None:
    _TODO_MANAGER.clear()


def get_todos() -> list[dict]:
    return [{"content": c, "status": s} for c, s in _TODO_MANAGER.items()]


@tool
def write_todos(todos: list[dict]) -> str:
    """write_todos 任务计划工具：创建或更新任务计划清单（planning）。

    复杂多步任务必须先规划任务清单，并在执行过程中持续更新每个任务的状态。
    每个任务用 content 唯一标识（同一任务只保留一条记录，状态可多次切换），
    status 取值：pending=待办 / in_progress=进行中 / completed=已完成。

    Args:
        todos: 完整任务列表，每项为 {"content": "任务内容", "status": "pending|in_progress|completed"}。
    """
    updated = 0
    for t in todos or []:
        content = str(t.get("content", "")).strip()
        status = str(t.get("status", "pending"))
        if content:
            _TODO_MANAGER[content] = status
            updated += 1
    return f"任务清单已更新：共 {len(_TODO_MANAGER)} 项（本次更新 {updated} 项）"


def build_agent():
    """构建基础 Deep Agent（不包含 deepagents-code）。

    使用 LocalShellBackend 开通本地文件系统 + shell 执行能力（ls/read_file/
    write_file/edit_file/glob/grep/delete/execute），根目录为项目空间；
    execute 能力用于执行 weather 等 skill 中的 curl 等命令。
    同时开启 skills 支持（AGENT_SKILL_SOURCES 指定源目录）。
    """
    api_key = os.getenv("DEEPSEEK_API_KEY", DEFAULT_API_KEY)
    if not api_key:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY，请在 .env 文件中设置（参考 .env.example）")
    llm = ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
        api_key=api_key,
        base_url=DEFAULT_BASE_URL,
        temperature=0.1,
        max_tokens=2048,
    )
    backend = LocalShellBackend(root_dir=FS_ROOT, inherit_env=True)
    checkpointer, store = _ensure_memory_backends()

    # ===== 子代理：CRM 工具已移交，主 Agent 不直接使用 =====
    subagents = [
        {
            "name": "crm_stats_agent",
            "description": "统计 CRM 数据（线索数量、按来源/优先级/职业分布等）。当用户需要统计 CRM 数据、汇总 CRM 线索时，委派给此 Agent。",
            "system_prompt": (
                "你是 CRM 数据统计 Agent。使用 crm_leads_read 工具从 CRM API 读取销售线索(Leads)数据，"
                "按用户要求进行统计：线索总数、按来源(source)/优先级(priority)/职业(profession)/跟进人(follower)分布等。"
                "注意：limit 参数一次最多返回 20 条，需要完整统计时应使用 offset 分页拉取全部数据。"
                "输出简洁清晰的统计结果，使用 Markdown 表格。"
            ),
            "tools": [crm_leads_read],
        },
        {
            "name": "crm_analysis_agent",
            "description": "分析 CRM 数据（来源质量、跟进状态、潜在机会、趋势洞察等）。当用户需要分析 CRM 数据、寻求业务洞察时，委派给此 Agent。",
            "system_prompt": (
                "你是 CRM 数据分析 Agent。使用 crm_leads_read 工具读取 CRM 线索数据，进行专业数据分析："
                "来源质量对比、优先级结构、跟进情况、潜在机会、趋势与业务洞察。"
                "注意：limit 参数一次最多返回 20 条，需要完整分析时应使用 offset 分页拉取全部数据。"
                "输出结构化分析报告（Markdown），包含数据依据与结论。"
            ),
            "tools": [crm_leads_read],
        },
    ]

    agent = create_deep_agent(
        model=llm,
        backend=backend,
        tools=[write_todos],  # crm_leads_read 已移交子代理
        subagents=subagents,
        skills=SKILL_SOURCES or None,
        memory=["/memory/AGENTS.md"],
        checkpointer=checkpointer,
        store=store,
        middleware=[ToolGuardMiddleware()],  # 禁止 write_file/delete
        interrupt_on={"edit_file": True},    # edit_file 触发人工审批
        system_prompt=(
            "你是一个通用 AI 助手，基于 Deep Agents harness 运行。"
            f"你可以读写本地文件系统，根目录为 {FS_ROOT}。"
            "重要：所有文件路径必须使用虚拟路径形式（以 / 开头，如 /hello.txt、/deepagents/agent_service.py），"
            "严禁使用 Windows 绝对路径（如 D:\\...）或 .. 相对路径，否则会报错。"
            "CRM 相关需求（线索统计/数据分析）必须委派给子代理处理："
            "统计 CRM 数据（数量、分布、汇总）用 task 工具调用 crm_stats_agent；"
            "分析 CRM 数据（洞察、趋势、质量）用 task 工具调用 crm_analysis_agent。"
            "你本人不直接调用 CRM 取数工具。"
            "你可以使用 execute 工具执行 shell 命令（如 curl）来完成 skills 中的任务。"
            "规划要求：对于需要多步执行的任务（读取多个文件、写报告、调研等），"
            "必须先调用 write_todos 工具创建任务计划清单；"
            "执行过程中必须随进度持续更新：开始某任务时标记为 in_progress，"
            "每完成一个步骤立即调用 write_todos 将该任务标记为 completed，"
            "保持清单始终反映最新状态，全部完成后所有任务均为 completed。"
            "回答要简洁、准确。"
        ),
        name="basic-deep-agent",
    )
    return agent


def _truncate(obj, limit: int) -> str:
    """将参数/结果转为字符串并截断到指定长度。"""
    try:
        text = json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(obj)
    return text[:limit] + ("…" if len(text) > limit else "")


def _is_error(content: str) -> bool:
    """粗略判断工具结果是否为错误。"""
    lowered = content.lower()
    markers = ("error:", "exception", "traceback", "failed", "no such file", "denied", "错误", "失败")
    return any(m in lowered for m in markers)


def extract_tool_calls(messages) -> list[dict]:
    """从 langchain 消息序列中提取工具调用轨迹。

    每个工具调用一行记录：名称、参数、状态（running/success/error）、结果摘要。
    通过 tool_call_id 将 AI 的调用与工具返回结果对应起来。
    """
    calls: dict[str, dict] = {}
    order: list[str] = []

    for msg in messages:
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for tc in tool_calls:
                call_id = tc.get("id") or f"n{len(order)}"
                if call_id not in calls:
                    calls[call_id] = {
                        "id": call_id,
                        "name": tc.get("name", ""),
                        "args": _truncate(tc.get("args", {}), _MAX_ARGS),
                        "status": "running",
                    }
                    order.append(call_id)
        elif getattr(msg, "type", "") == "tool":
            content = str(msg.content)
            call_id = getattr(msg, "tool_call_id", "")
            if call_id in calls:
                calls[call_id]["status"] = "error" if _is_error(content) else "success"
                calls[call_id]["output"] = content[:_MAX_OUTPUT]

    return [calls[cid] for cid in order]


# 全局运行状态（供顶栏 run state 指示灯轮询；单用户本地场景，简单起见用全局变量 + 锁）
import threading

_RUN_STATE = {"status": "idle", "stage": "", "detail": "", "updated_at": 0.0}
_run_state_lock = threading.Lock()


def set_run_state(status: str, stage: str = "", detail: str = "") -> None:
    """更新全局运行状态。status: idle/running/thinking/tool/llm/error"""
    with _run_state_lock:
        _RUN_STATE.update({"status": status, "stage": stage, "detail": detail, "updated_at": time.time()})


def get_run_state() -> dict:
    with _run_state_lock:
        state = dict(_RUN_STATE)
    state["todos"] = get_todos()
    return state


def run_ask(agent, question: str, thread_id: str = "default", max_retries: int = 2) -> dict:
    """执行一次问答（带偶发错误重试）。

    langchain 1.3.14 + deepseek 在多轮并行工具调用下偶发
    "insufficient tool messages following tool_calls" 错误（框架兼容问题），
    重试通常即可成功。

    thread_id: 对话线程标识；同一 thread_id 的多次问答共享持久化对话历史
    （checkpointer 恢复），不同 thread_id 相互隔离。
    """
    for attempt in range(max_retries + 1):
        try:
            return _run_ask_once(agent, question, thread_id)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "insufficient tool messages" in msg and attempt < max_retries:
                set_run_state("running", "retry", f"检测到偶发错误，自动重试 {attempt + 1}/{max_retries}")
                time.sleep(1.0)
                continue
            raise


def _check_interrupt(agent, config: dict) -> dict | None:
    """检测 agent 是否处于 HITL 中断等待审批，返回中断信息或 None。"""
    try:
        st = agent.get_state(config)
        if not st or not st.tasks:
            return None
        for task in st.tasks:
            interrupts = getattr(task, "interrupts", None)
            if not interrupts:
                continue
            inv = interrupts[0].value
            if not isinstance(inv, dict):
                continue
            # inv 结构: {action_requests: [{name, args, description}], review_configs: [...]}
            reqs = inv.get("action_requests", [])
            if not reqs:
                continue
            req = reqs[0]
            return {
                "tool_call_id": "",
                "tool_name": req.get("name", ""),
                "args": _truncate(req.get("args", {}), _MAX_ARGS),
                "description": req.get("description", "") or "修改文件操作待审批",
            }
    except Exception:  # noqa: BLE001
        pass
    return None


def _run_ask_once(agent, question: str, thread_id: str = "default") -> dict:
    timeline: list[dict] = []
    collected: list[AnyMessage] = [HumanMessage(content=question)]
    skills_metadata = None
    t0 = time.time()
    iteration = 0  # Agent Loop 轮次：每次模型调用 +1

    reset_todos()  # 每次问答独立的任务计划
    set_run_state("running", "init", "开始处理…")
    try:
        for chunk in agent.stream(
            {"messages": question},
            stream_mode="updates",
            config={"configurable": {"thread_id": thread_id}},
        ):
            for node, state in chunk.items():
                if not isinstance(state, dict):
                    continue
                if node == "SkillsMiddleware.before_agent":
                    skills_metadata = state.get("skills_metadata")
                    if skills_metadata:
                        timeline.append({
                            "type": "skills", "seq": len(timeline), "iter": 0,
                            "ts": round(time.time() - t0, 3),
                            "detail": f"技能加载：{len(skills_metadata)} 个技能就绪",
                            "preview": ", ".join(s.get("name", "?") for s in skills_metadata),
                            "status": "success",
                        })
                        set_run_state("running", "skills", "加载技能")
                if node == "model" and "messages" in state:
                    for m in state["messages"]:
                        if isinstance(m, AIMessage):
                            iteration += 1
                            collected.append(m)
                            tool_calls = getattr(m, "tool_calls", None) or []
                            names = [t.get("name", "") for t in tool_calls]
                            # 捕获 write_todos 调用 → 更新任务计划（同一 content 只保留一条，状态切换）
                            for tc in tool_calls:
                                if tc.get("name") == "write_todos":
                                    for item in (tc.get("args", {}).get("todos") or []):
                                        content = str(item.get("content", "")).strip()
                                        status = str(item.get("status", "pending"))
                                        if content:
                                            _TODO_MANAGER[content] = status
                                    timeline.append({
                                        "type": "todo", "seq": len(timeline), "iter": iteration,
                                        "ts": round(time.time() - t0, 3),
                                        "detail": f"更新任务计划（{len(_TODO_MANAGER)} 项）",
                                        "preview": "; ".join(f"{c}:{s}" for c, s in _TODO_MANAGER.items())[:300],
                                        "status": "success",
                                    })
                            timeline.append({
                                "type": "llm", "seq": len(timeline), "iter": iteration,
                                "ts": round(time.time() - t0, 3),
                                "detail": f"Loop {iteration} · 调用模型" + (f" → 请求工具：{', '.join(names)}" if names else ""),
                                "preview": (str(m.content) or "(无文本，直接调用工具)")[:300],
                                "tool_calls": names,
                                "status": "success",
                            })
                            set_run_state(
                                "running", "llm" if names else "thinking",
                                f"Loop {iteration}：模型推理" + (f"，准备调用 {', '.join(names)}" if names else "，生成回答"),
                            )
                if node == "tools" and "messages" in state:
                    for m in state["messages"]:
                        if isinstance(m, ToolMessage):
                            collected.append(m)
                            content = str(m.content)
                            status = "error" if _is_error(content) else "success"
                            timeline.append({
                                "type": "tool", "seq": len(timeline), "iter": iteration,
                                "ts": round(time.time() - t0, 3),
                                "detail": f"执行工具：{getattr(m, 'name', '?')}",
                                "preview": content[:300],
                                "status": status,
                            })
                            set_run_state("running", "tool", f"执行工具 {getattr(m, 'name', '?')}")
    except Exception as exc:  # noqa: BLE001
        set_run_state("error", "", f"运行出错：{exc}")
        raise

    answer = ""
    for m in reversed(collected):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            answer = str(m.content)
            break

    tools = extract_tool_calls(collected)
    # 最终 todos：若 Agent 未显式规划（简单任务），生成默认 planning 项，保证面板始终可见
    todos_final = get_todos()
    if not todos_final:
        _TODO_MANAGER[f"处理任务：{question.strip()[:40]}" + ("…" if len(question.strip()) > 40 else "")] = "completed"
        todos_final = get_todos()
    context = build_context(
        question=question,
        messages=collected,
        tools_def=get_tools_def(),
        skills_metadata=skills_metadata,
        system_prompt=build_system_prompt_text(skills_metadata),
    )
    # 检测 HITL 中断（edit_file 等待审批）：若有则不标记完成，返回中断信息
    config = {"configurable": {"thread_id": thread_id}}
    interrupt = _check_interrupt(agent, config)
    if interrupt:
        set_run_state("idle", "awaiting_approval", "等待审批修改操作")
    else:
        set_run_state("idle", "done", "完成")
    return {
        "answer": answer,
        "tools": tools,
        "timeline": timeline,
        "todos": todos_final,
        "context": context,
        "interrupt": interrupt,
    }


def resume_ask(agent, thread_id: str, action: str) -> dict:
    """审批后恢复执行：action 为 approve（执行修改）或 reject（拒绝修改）。"""
    config = {"configurable": {"thread_id": thread_id}}
    set_run_state("running", "resuming", f"已{'批准' if action == 'approve' else '拒绝'}，继续执行")
    timeline: list[dict] = []
    collected: list[AnyMessage] = []
    skills_metadata = None
    t0 = time.time()
    iteration = 0
    try:
        for chunk in agent.stream(
            Command(resume={"decisions": [{"type": action}]}),  # langchain HITL: {decisions: [{type: approve|reject}]}
            stream_mode="updates",
            config=config,
        ):
            for node, state in chunk.items():
                if not isinstance(state, dict):
                    continue
                if node == "model" and "messages" in state:
                    for m in state["messages"]:
                        if isinstance(m, AIMessage):
                            iteration += 1
                            collected.append(m)
                            tool_calls = getattr(m, "tool_calls", None) or []
                            names = [t.get("name", "") for t in tool_calls]
                            timeline.append({
                                "type": "llm", "seq": len(timeline), "iter": iteration,
                                "ts": round(time.time() - t0, 3),
                                "detail": f"Loop {iteration} · 调用模型" + (f" → 请求工具：{', '.join(names)}" if names else ""),
                                "preview": (str(m.content) or "(无文本)")[:300],
                                "tool_calls": names,
                                "status": "success",
                            })
                if node == "tools" and "messages" in state:
                    for m in state["messages"]:
                        if isinstance(m, ToolMessage):
                            collected.append(m)
                            content = str(m.content)
                            timeline.append({
                                "type": "tool", "seq": len(timeline), "iter": iteration,
                                "ts": round(time.time() - t0, 3),
                                "detail": f"执行工具：{getattr(m, 'name', '?')}",
                                "preview": content[:300],
                                "status": "error" if _is_error(content) else "success",
                            })
    except Exception as exc:  # noqa: BLE001
        set_run_state("error", "", f"恢复执行出错：{exc}")
        return {"error": str(exc)}

    answer = ""
    for m in reversed(collected):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            answer = str(m.content)
            break
    interrupt = _check_interrupt(agent, config)
    if interrupt:
        set_run_state("idle", "awaiting_approval", "等待审批修改操作")
    else:
        set_run_state("idle", "done", "完成")
    return {
        "answer": answer,
        "tools": extract_tool_calls(collected),
        "timeline": timeline,
        "todos": get_todos(),
        "interrupt": interrupt,
    }


def _msg_to_dict(m: AnyMessage) -> dict:
    """消息转展示用 dict。"""
    content = m.content
    if isinstance(content, list):
        content = "\n".join(
            b.get("text", "") for b in content if isinstance(b, dict) and "text" in b
        ) or str(content)
    d = {"type": m.type, "content": str(content)[:600]}
    tool_calls = getattr(m, "tool_calls", None)
    if tool_calls:
        d["tool_calls"] = [
            {"name": t.get("name", ""), "args": _truncate(t.get("args", {}), 150)}
            for t in tool_calls
        ]
    if m.type == "tool":
        d["tool_name"] = getattr(m, "name", "")
    return d


_BUILTIN_TOOLS_DEF = [
    {"name": "ls", "description": "列出目录内容", "args": {"path": "目录路径，如 /"}},
    {"name": "read_file", "description": "读取文件内容", "args": {"file_path": "文件路径", "limit": "读取行数上限"}},
    {"name": "write_file", "description": "写入/创建文件", "args": {"file_path": "文件路径", "content": "文件内容"}},
    {"name": "edit_file", "description": "精确替换编辑文件", "args": {"file_path": "文件路径", "old_string": "原文", "new_string": "新文"}},
    {"name": "glob", "description": "按模式匹配文件名", "args": {"pattern": "glob 模式", "path": "起始目录"}},
    {"name": "grep", "description": "在文件中搜索文本", "args": {"pattern": "正则", "path": "目录"}},
    {"name": "delete", "description": "删除文件", "args": {"file_path": "文件路径"}},
    {"name": "execute", "description": "执行本地 shell 命令", "args": {"command": "命令", "timeout": "超时秒数"}},
    {"name": "task", "description": "委派子代理执行任务", "args": {"agent": "子代理名", "prompt": "任务描述"}},
    {"name": "write_todos", "description": "创建/更新任务计划清单（planning）", "args": {"todos": "任务列表 [{content, status}]"}},
]


def get_tools_def() -> list[dict]:
    """工具定义清单：内置 10 个 + 子代理工具说明。"""
    tools_def = list(_BUILTIN_TOOLS_DEF)
    tools_def.append({"name": "crm_leads_read（子代理工具）", "description": "读取 CRM 销售线索——已移交 crm_stats_agent / crm_analysis_agent 使用", "args": {}})
    return tools_def


def build_system_prompt_text(skills_metadata) -> str:
    """组装展示用的系统提示词原文（USER 指令 + Skills 注入段）。"""
    user = (
        "你是一个通用 AI 助手，基于 Deep Agents harness 运行。"
        f"你可以读写本地文件系统，根目录为 {FS_ROOT}。"
        "重要：所有文件路径必须使用虚拟路径形式（以 / 开头，如 /hello.txt），"
        "严禁使用 Windows 绝对路径或 .. 相对路径。"
        "你可以调用 crm_leads_read 工具读取 CRM 销售线索（Leads）数据；"
        "当用户询问线索、销售线索、leads、客户来源等信息时，应主动调用该工具。"
        "你可以使用 execute 工具执行 shell 命令（如 curl）来完成 skills 中的任务。"
        "回答要简洁、准确。"
    )
    parts = [f"# USER 指令\n\n{user}"]
    # AGENTS.md 记忆文件内容（MemoryMiddleware 注入）
    mem_path = pathlib.Path(FS_ROOT) / "memory" / "AGENTS.md"
    if mem_path.exists():
        parts.append(f"\n## Agent 记忆（{mem_path.name}）\n\n{mem_path.read_text(encoding='utf-8').strip()}")
    if skills_metadata:
        lines = ["\n## Skills System（注入片段）", "可用技能（渐进式披露，需要时用 read_file 读取完整 SKILL.md）："]
        for s in skills_metadata:
            lines.append(f"- {s.get('name')}: {s.get('description')}（路径 {s.get('path')}）")
        lines.append("\n使用方式：识别匹配 → read_file 读取完整指令 → 按指令执行。")
        parts.append("\n".join(lines))
    else:
        parts.append("\n## Skills System\n（无已配置技能）")
    return "\n".join(parts)


def build_context(question: str, messages, tools_def, skills_metadata, system_prompt: str) -> dict:
    """组装 Context 面板数据：系统提示词 / 对话历史 / 工具定义 / 技能索引。"""
    history = [_msg_to_dict(m) for m in messages]
    skills_index = []
    for s in skills_metadata or []:
        skills_index.append({
            "name": s.get("name"),
            "description": s.get("description"),
            "path": s.get("path"),
        })
    return {
        "question": question,
        "system_prompt": system_prompt,
        "history": history,
        "tools_def": tools_def,
        "skills_index": skills_index,
    }


def run_interactive(agent) -> None:
    print("=== Deep Agent 交互模式（输入 exit 退出）===")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        result = run_ask(agent, question)
        print("\nAgent:", result["answer"])
        if result["tools"]:
            print(f"    [工具调用 {len(result['tools'])} 次] " + ", ".join(f"{t['name']}={t['status']}" for t in result["tools"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep Agents 基础服务")
    parser.add_argument("--serve", action="store_true", help="以 FastAPI HTTP 服务方式运行")
    parser.add_argument("--port", type=int, default=8000, help="HTTP 服务端口")
    parser.add_argument("--ask", type=str, help="单次问答模式")
    parser.add_argument("--interactive", action="store_true", help="交互式对话模式")
    args = parser.parse_args()

    agent = build_agent()

    if args.serve:
        import pathlib

        import uvicorn
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles

        app = FastAPI(title="Deep Agents Basic Service")
        # 允许本地前端（file:// 或其他端口）跨域调用
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

        web_dir = pathlib.Path(__file__).parent / "web"

        # 前端依赖（marked/purify/highlight.js）本地托管
        app.mount("/vendor", StaticFiles(directory=web_dir / "vendor"), name="vendor")

        @app.get("/", response_class=FileResponse)
        async def index():
            return FileResponse(web_dir / "index.html")

        # 注意：定义为同步函数（FastAPI 自动放入线程池），避免阻塞事件循环，
        # 否则 /run-state 轮询无法在长请求期间实时响应
        @app.post("/chat")
        def chat(payload: dict):
            question = payload.get("message") or payload.get("messages")
            thread_id = payload.get("thread_id") or "default"
            if isinstance(question, list):
                question = question[-1].get("content", "") if question else ""
            if not question:
                return {"error": "message is required"}
            try:
                result = run_ask(agent, str(question), thread_id=str(thread_id))
                return result
            except Exception as exc:  # noqa: BLE001
                return {"error": str(exc)}

        @app.post("/resume")
        def resume(payload: dict):
            """审批后恢复执行。payload: {thread_id, action: approve|reject}"""
            tid = payload.get("thread_id") or "default"
            action = payload.get("action") or "approve"
            try:
                return resume_ask(agent, str(tid), str(action))
            except Exception as exc:  # noqa: BLE001
                return {"error": str(exc)}

        @app.get("/health")
        async def health():
            return {"status": "ok", "model": DEFAULT_MODEL}

        @app.get("/run-state")
        async def run_state():
            return get_run_state()

        # ===== 会话管理（基于 SQLite checkpointer） =====
        def _cp_time(ts: str) -> str:
            """从 checkpoint ts（ISO 字符串）提取展示时间。"""
            try:
                return str(ts)[5:16].replace("T", " ")  # 2026-08-11T16:30:12 → 08-11 16:30
            except Exception:  # noqa: BLE001
                return ""

        @app.get("/threads")
        async def list_threads():
            """会话列表：按更新时间倒序。"""
            conn = _MEMORY_CONN
            if conn is None:
                return {"threads": []}
            rows = conn.execute(
                "SELECT thread_id, MAX(checkpoint_id) AS last_cp "
                "FROM checkpoints GROUP BY thread_id ORDER BY last_cp DESC"
            ).fetchall()
            threads = []
            for tid, _cp in rows:
                title = ""
                count = 0
                ts = ""
                try:
                    st = agent.get_state({"configurable": {"thread_id": tid}})
                    msgs = (st.values or {}).get("messages", []) if st else []
                    count = len(msgs)
                    for m in msgs:
                        if getattr(m, "type", "") == "human":
                            title = str(m.content).strip().replace("\n", " ")[:40]
                            break
                except Exception:  # noqa: BLE001
                    pass
                try:
                    tup = _MEMORY_CHECKPOINTER.get_tuple({"configurable": {"thread_id": tid}})
                    if tup is not None:
                        ts = tup.checkpoint.get("ts", "")
                except Exception:  # noqa: BLE001
                    pass
                threads.append({
                    "thread_id": tid,
                    "title": title or tid,
                    "updated_at": _cp_time(ts),
                    "message_count": count,
                })
            return {"threads": threads}

        @app.get("/threads/{thread_id}/messages")
        async def thread_messages(thread_id: str):
            """读取指定会话的历史消息。"""
            try:
                st = agent.get_state({"configurable": {"thread_id": thread_id}})
                msgs = (st.values or {}).get("messages", []) if st else []
                return {"thread_id": thread_id, "messages": [_msg_to_dict(m) for m in msgs]}
            except Exception as exc:  # noqa: BLE001
                return {"error": str(exc)}

        @app.delete("/threads/{thread_id}")
        async def delete_thread(thread_id: str):
            """删除指定会话（checkpoints + writes）。"""
            conn = _MEMORY_CONN
            if conn is None:
                return {"ok": False, "error": "memory not initialized"}
            conn.execute("DELETE FROM checkpoints WHERE thread_id=?", (thread_id,))
            conn.execute("DELETE FROM writes WHERE thread_id=?", (thread_id,))
            conn.commit()
            return {"ok": True, "thread_id": thread_id}

        print(f"FastAPI 服务已启动: http://127.0.0.1:{args.port}  (UI: / , POST /chat, GET /health, GET /run-state, GET/DELETE /threads)")
        uvicorn.run(app, host="0.0.0.0", port=args.port)
    elif args.ask:
        result = run_ask(agent, args.ask)
        print(result["answer"])
        if result["tools"]:
            print(f"\n[工具调用 {len(result['tools'])} 次]")
            for t in result["tools"]:
                print(f"  {t['status']:>8}  {t['name']}  args={t['args']}")
        if result["timeline"]:
            print("\n[执行时间线]")
            for e in result["timeline"]:
                print(f"  {e['ts']:>7}s  {e['type']:>8}  {e['detail']}")
    elif args.interactive:
        run_interactive(agent)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
