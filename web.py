#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Aligo 商旅助手 - Web UI
FastAPI 后端 + 对话式聊天界面
"""
import asyncio
import json
import os
import sys
import uuid
import time
import logging
from pathlib import Path

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from agentscope.model import OpenAIChatModel
from config_agentscope import init_agentscope
from config import LLM_CONFIG, SYSTEM_CONFIG, RESILIENCE_CONFIG
from context.memory_manager import MemoryManager
from utils.circuit_breaker import CircuitBreaker, CircuitOpenError
from utils.llm_resilience import retry_with_backoff
from agents.intention_agent import IntentionAgent
from agents.orchestration_agent import OrchestrationAgent
from agentscope.message import Msg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("web")

@asynccontextmanager
async def lifespan(app: FastAPI):
    await state.initialize()
    yield

app = FastAPI(title="Aligo 商旅助手", version="1.0", lifespan=lifespan)


# --------------- 系统实例（懒初始化） ---------------

class AppState:
    def __init__(self):
        self.initialized = False
        self.user_id = "web_user"
        self.session_id = str(uuid.uuid4())[:8]
        self.memory_manager = None
        self.orchestrator = None
        self.intention_agent = None
        self.model = None
        self._agent_cache = {}
        self.circuit_breaker = None

    async def initialize(self):
        if self.initialized:
            return

        init_agentscope()

        timeout_sec = SYSTEM_CONFIG.get("timeout", 60)
        self.model = OpenAIChatModel(
            model_name=LLM_CONFIG["model_name"],
            api_key=LLM_CONFIG["api_key"],
            client_kwargs={
                "base_url": LLM_CONFIG["base_url"],
                "timeout": float(timeout_sec),
            },
            temperature=LLM_CONFIG.get("temperature", 0.7),
            max_tokens=LLM_CONFIG.get("max_tokens", 2000),
        )

        self.memory_manager = MemoryManager(
            user_id=self.user_id,
            session_id=self.session_id,
            llm_model=self.model,
        )

        self.intention_agent = IntentionAgent(
            name="IntentionAgent", model=self.model
        )

        from agents.lazy_agent_registry import LazyAgentRegistry
        lazy_registry = LazyAgentRegistry(
            model=self.model,
            cache=self._agent_cache,
            memory_manager=self.memory_manager,
        )

        self.orchestrator = OrchestrationAgent(
            name="OrchestrationAgent",
            agent_registry=lazy_registry,
            memory_manager=self.memory_manager,
        )

        rc = RESILIENCE_CONFIG
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=rc.get("circuit_failure_threshold", 5),
            recovery_timeout_sec=rc.get("circuit_recovery_timeout_sec", 60.0),
            half_open_successes=rc.get("circuit_half_open_successes", 2),
        )

        self.initialized = True
        logger.info(f"System initialized (user={self.user_id}, session={self.session_id})")

    async def process_query(self, user_input: str) -> dict:
        """处理用户查询，返回结构化结果"""
        if self.circuit_breaker:
            try:
                self.circuit_breaker.raise_if_open()
            except CircuitOpenError:
                return {"error": "服务暂时不可用，请稍后再试。", "type": "circuit_open"}

        rc = RESILIENCE_CONFIG
        max_retries = rc.get("max_retries", 3)

        # 1. 获取长期记忆摘要与上下文
        long_term_summary = await self._get_long_term_summary(user_input)
        recent_context = self.memory_manager.short_term.get_recent_context(n_turns=5)
        context_messages = []
        if long_term_summary:
            context_messages.append(Msg(name="system", content=long_term_summary, role="system"))
        for msg in recent_context:
            context_messages.append(Msg(name=msg["role"], content=msg["content"], role=msg["role"]))
        context_messages.append(Msg(name="user", content=user_input, role="user"))

        # 2. 意图识别
        intention_result = None
        try:
            intention_result = await retry_with_backoff(
                lambda: self.intention_agent.reply(context_messages),
                max_retries=max_retries,
                base_delay_sec=rc.get("retry_base_delay_sec", 1.0),
                max_delay_sec=rc.get("retry_max_delay_sec", 30.0),
            )
            if self.circuit_breaker:
                self.circuit_breaker.record_success()
        except CircuitOpenError:
            raise
        except Exception as e:
            if self.circuit_breaker:
                self.circuit_breaker.record_failure()
            raise

        # 3. 解析意图识别结果
        try:
            intention_data = json.loads(intention_result.content)
        except json.JSONDecodeError:
            return {"error": "无法理解您的需求，请重新描述", "type": "parse_error"}

        # 4. 添加用户输入到短期记忆
        self.memory_manager.add_message("user", user_input)

        # 5. 调度智能体
        orchestration_result = None
        try:
            orchestration_result = await retry_with_backoff(
                lambda: self.orchestrator.reply(intention_result),
                max_retries=max_retries,
                base_delay_sec=rc.get("retry_base_delay_sec", 1.0),
                max_delay_sec=rc.get("retry_max_delay_sec", 30.0),
            )
            if self.circuit_breaker:
                self.circuit_breaker.record_success()
        except CircuitOpenError:
            raise
        except Exception as e:
            if self.circuit_breaker:
                self.circuit_breaker.record_failure()
            raise

        # 5. 解析执行结果
        try:
            result_data = json.loads(orchestration_result.content)
        except json.JSONDecodeError:
            result_data = {"error": "解析结果失败"}

        self.memory_manager.add_message("assistant", json.dumps(result_data, ensure_ascii=False))

        # 6. 格式化为前端可渲染的消息块
        messages = self._format_results(result_data)
        agents_called = self._get_agents_called(result_data)
        return {"type": "success", "messages": messages, "agents": agents_called}

    def _get_agents_called(self, result_data: dict) -> list:
        results = result_data.get("results", [])
        agents = []
        display_names = {
            "event_collection": "事项收集",
            "preference": "偏好管理",
            "itinerary_planning": "行程规划",
            "information_query": "信息查询",
            "rag_knowledge": "知识库查询",
            "memory_query": "记忆查询",
        }
        for r in results:
            name = r.get("agent_name", "")
            status = r.get("status", "")
            agents.append({
                "name": display_names.get(name, name),
                "status": status,
            })
        return agents

    def _format_results(self, result_data: dict) -> list:
        """将结果数据格式化为前端可渲染的消息块列表。逻辑与 CLI _generate_human_response + _display_results 完全对齐。"""
        messages = []
        results = result_data.get("results", [])

        if not results:
            status = result_data.get("status", "unknown")
            if status == "no_agents":
                messages.append({
                    "type": "text",
                    "content": "✓ 好的，我已记录下来。",
                })
                messages.append({
                    "type": "hint",
                    "content": "您可以继续补充信息，或者尝试：\n  • 规划行程：「帮我规划去北京的行程」\n  • 查询信息：「北京的天气怎么样」\n  • 问问题：「差旅标准是多少」",
                })
            else:
                messages.append({
                    "type": "text",
                    "content": "未能获取有效结果，请重新描述您的需求。",
                })
            return messages

        has_output = False
        for result in results:
            agent_name = result.get("agent_name", "")
            status = result.get("status", "")
            data = result.get("data", {})
            shown = False

            # 处理失败的智能体
            if status == "error":
                error_msg = data.get("error", "未知错误")
                display = self._agent_display_name(agent_name)
                messages.append({
                    "type": "error",
                    "content": f"{display}执行失败: {error_msg}",
                })
                has_output = True
                continue

            # 只处理成功的智能体 (RAG 的 no_knowledge 视为一种特殊的成功/提示)
            if status != "success" and not (agent_name == "rag_knowledge" and status == "no_knowledge"):
                continue

            # --- 特定 Agent 处理 ---

            # 行程规划
            if agent_name == "itinerary_planning":
                itinerary = data.get("itinerary")
                if not itinerary and "data" in data and isinstance(data["data"], dict):
                    itinerary = data["data"].get("itinerary")
                if itinerary:
                    messages.append({
                        "type": "itinerary",
                        "content": itinerary,
                    })
                    shown = True

            # 偏好管理
            elif agent_name == "preference":
                raw_prefs = data.get("preferences")
                if not raw_prefs and "data" in data and isinstance(data["data"], dict):
                    raw_prefs = data["data"].get("preferences")

                if isinstance(raw_prefs, dict):
                    prefs_list = raw_prefs.get("preferences", [])
                else:
                    prefs_list = raw_prefs if isinstance(raw_prefs, list) else []

                if prefs_list:
                    type_names = {
                        "home_location": "常驻地",
                        "transportation_preference": "交通偏好",
                        "hotel_brands": "酒店偏好",
                        "airlines": "航空公司偏好",
                        "seat_preference": "座位偏好",
                        "meal_preference": "餐食偏好",
                        "budget_level": "预算等级",
                    }
                    items = []
                    for pref in prefs_list:
                        ptype = pref.get("type", "")
                        pvalue = pref.get("value", "")
                        action = pref.get("action", "replace")
                        display_type = type_names.get(ptype, ptype)
                        action_text = "追加" if action == "append" else "设置为"
                        items.append(f"{display_type} {action_text} {pvalue}")

                    has_itinerary = any(r.get("agent_name") == "itinerary_planning" for r in results)
                    messages.append({
                        "type": "preferences",
                        "content": {"items": items, "has_itinerary": has_itinerary},
                    })
                    shown = True
                else:
                    err = data.get("error", "")
                    if err:
                        messages.append({
                            "type": "text",
                            "content": f"偏好未保存: {err}",
                        })
                        shown = True

            # 事项收集
            elif agent_name == "event_collection":
                origin = data.get("origin")
                if not origin and "data" in data and isinstance(data["data"], dict):
                    origin = data["data"].get("origin")
                destination = data.get("destination")
                if not destination and "data" in data and isinstance(data["data"], dict):
                    destination = data["data"].get("destination")
                start_date = data.get("start_date")
                if not start_date and "data" in data and isinstance(data["data"], dict):
                    start_date = data["data"].get("start_date")
                end_date = data.get("end_date")
                if not end_date and "data" in data and isinstance(data["data"], dict):
                    end_date = data["data"].get("end_date")
                missing_info = data.get("missing_info") or []
                if not missing_info and "data" in data and isinstance(data["data"], dict):
                    missing_info = data["data"].get("missing_info") or []

                has_itinerary = any(r.get("agent_name") == "itinerary_planning" for r in results)
                info_shown = False
                if not has_itinerary:
                    if destination or origin:
                        info = {}
                        if origin:
                            info["出发地"] = origin
                        if destination:
                            info["目的地"] = destination
                        if start_date:
                            info["出发日期"] = start_date
                        if end_date:
                            info["返程日期"] = end_date
                        messages.append({
                            "type": "event_collected",
                            "content": {"info": info},
                        })
                        info_shown = True

                if missing_info:
                    messages.append({
                        "type": "hint",
                        "content": f"还需要补充: {', '.join(missing_info)}",
                    })
                    info_shown = True

                if info_shown:
                    shown = True

            # 信息查询
            elif agent_name == "information_query":
                query_results = data.get("results")
                if not query_results and "data" in data and isinstance(data["data"], dict):
                    query_results = data["data"].get("results")
                if not query_results:
                    query_results = data

                if not isinstance(query_results, dict):
                    query_results = {}

                summary = query_results.get("summary", "")
                sources = query_results.get("sources", []) or []
                message = query_results.get("message", "")
                error = query_results.get("error", "")

                if summary:
                    messages.append({"type": "text", "content": summary})
                    shown = True
                elif message:
                    messages.append({"type": "text", "content": message})
                    shown = True
                elif error:
                    messages.append({"type": "text", "content": error})
                    shown = True

                if sources:
                    cleaned = []
                    for s in sources[:3]:
                        url = s.get("url", "") if isinstance(s, dict) else str(s)
                        cleaned.append(url)
                    messages.append({
                        "type": "sources",
                        "content": cleaned,
                    })
                    shown = True

            # RAG 知识库查询
            elif agent_name == "rag_knowledge":
                answer = data.get("answer")
                if not answer and "data" in data and isinstance(data["data"], dict):
                    answer = data["data"].get("answer")
                if not answer:
                    answer = data.get("content")
                    if not answer and "data" in data and isinstance(data["data"], dict):
                        answer = data["data"].get("content")

                if isinstance(answer, dict):
                    answer = answer.get("answer", str(answer))

                if isinstance(answer, str) and answer.strip().startswith("{") and answer.strip().endswith("}"):
                    try:
                        obj = json.loads(answer)
                        if isinstance(obj, dict) and "answer" in obj:
                            answer = obj["answer"]
                    except (json.JSONDecodeError, TypeError):
                        pass

                if answer:
                    messages.append({"type": "markdown", "content": str(answer)})
                    shown = True

            # 记忆查询
            elif agent_name == "memory_query":
                query_result = data.get("answer") or data.get("result") or data.get("content")
                if not query_result and "data" in data and isinstance(data["data"], dict):
                    inner = data["data"]
                    query_result = inner.get("answer") or inner.get("result") or inner.get("content")
                if query_result:
                    messages.append({"type": "text", "content": str(query_result)})
                    shown = True

            # --- 通用兜底 (如果特定逻辑未生效) ---
            if not shown:
                fallback_content = ""
                common_keys = ["answer", "content", "result", "message", "summary", "text", "description"]

                for k in common_keys:
                    if k in data and isinstance(data[k], str) and data[k].strip():
                        fallback_content = data[k]
                        break

                if not fallback_content and "data" in data and isinstance(data["data"], dict):
                    for k in common_keys:
                        if k in data["data"] and isinstance(data["data"][k], str) and data["data"][k].strip():
                            fallback_content = data["data"][k]
                            break

                if fallback_content:
                    messages.append({"type": "text", "content": fallback_content})
                else:
                    display = self._agent_display_name(agent_name)
                    messages.append({
                        "type": "text",
                        "content": f"✓ {display}已完成",
                    })
                shown = True

            if shown:
                has_output = True

        if not has_output:
            messages.append({"type": "text", "content": "✓ 已处理您的请求。"})

        return messages

    def _agent_display_name(self, name: str) -> str:
        names = {
            "event_collection": "事项收集",
            "preference": "偏好管理",
            "itinerary_planning": "行程规划",
            "information_query": "信息查询",
            "rag_knowledge": "知识库查询",
            "memory_query": "记忆查询",
        }
        return names.get(name, name)

    async def _get_long_term_summary(self, user_input: str = "") -> str:
        summary_parts = []

        prefs = self.memory_manager.long_term.get_preference()
        if prefs:
            pref_lines = ["【用户背景信息】（来自长期记忆，可用于推断缺失信息）"]
            for pref_key, pref_value in prefs.items():
                if pref_value:
                    if isinstance(pref_value, list):
                        pref_lines.append(f"• {pref_key}: {', '.join(pref_value)}")
                    else:
                        pref_lines.append(f"• {pref_key}: {pref_value}")
            if len(pref_lines) > 1:
                summary_parts.extend(pref_lines)

        chat_summary = await self.memory_manager.get_long_term_summary_async(max_messages=50)
        if chat_summary:
            summary_parts.append("\n【历史会话总结】")
            summary_parts.append(chat_summary)

        all_trips = self.memory_manager.long_term.get_trip_history(limit=None)
        if all_trips:
            relevant_trips = []
            other_trips = []
            for trip in all_trips:
                origin = trip.get("origin", "") or ""
                destination = trip.get("destination", "") or ""
                if (origin and origin in user_input) or (destination and destination in user_input):
                    relevant_trips.append(trip)
                else:
                    other_trips.append(trip)
            trips_to_show = relevant_trips[:2] + other_trips[:1]
            if trips_to_show:
                summary_parts.append("\n【历史行程】")
                for i, trip in enumerate(trips_to_show[:3], 1):
                    origin = trip.get("origin", "未知")
                    destination = trip.get("destination", "未知")
                    start_date = trip.get("start_date", "")
                    purpose = trip.get("purpose", "")
                    summary_parts.append(
                        f"{i}. {origin} → {destination} ({start_date}) - {purpose}"
                    )

        return "\n".join(summary_parts) if summary_parts else ""


state = AppState()


# --------------- FastAPI 路由 ---------------

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent / "templates" / "chat.html"
    return html_path.read_text(encoding="utf-8")


@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    user_input = body.get("message", "").strip()
    if not user_input:
        return {"error": "消息不能为空"}

    try:
        result = await state.process_query(user_input)
    except CircuitOpenError:
        return {"error": "服务暂时不可用，请稍后再试。", "type": "circuit_open"}
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        return {"error": f"处理失败: {str(e)}", "type": "processing_error"}
    return result


@app.post("/api/reset")
async def reset():
    state.memory_manager.short_term.clear()
    return {"status": "ok", "message": "会话已重置"}


@app.get("/api/status")
async def status():
    ctx = state.memory_manager.get_full_context()
    return {
        "short_term": ctx["short_term"]["statistics"],
        "long_term": ctx["long_term"]["statistics"],
        "session_id": state.session_id,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
