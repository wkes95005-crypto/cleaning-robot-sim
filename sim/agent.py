"""Self-built Closed-Loop Local LLM AI Agent for the cleaning robot fleet.

Zero external dependencies (Python standard library only). Inspired by closed-loop Plan-and-Execute
robotic agent architectures, providing:
  - LocalLLMClient: Ollama native /api/chat (GBNF JSON Schema, keep_alive, unload, warmup) and
    OpenAI-compatible /v1/chat/completions endpoints.
  - Live model hot-switching (e.g. gemma3:4b <-> llama3.2:3b <-> rule) with automatic RAM unload,
    KV-cache warmup, and pause-and-resume of unfinished missions.
  - <10ms Emergency Safety Fast-Path bypassing the LLM for urgent stop/cancel phrases.
  - FIFO multi-command batch queue with per-command context auto-clear (preserving only active
    multi-turn clarification state when needed).
  - Sensing-gated Plan -> Execute -> Observe -> Re-Plan loop with structured reasoning traces.
"""
from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import json
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
from urllib import error as url_error
from urllib import request as url_request
import uuid

from .world import OBSTACLE_KINDS, ZONES, find_zones, resolve_zone

# Standalone urgent safety phrases (<10ms fast-path bypassing LLM)
EMERGENCY_STOP_ALL_PHRASES = {
    "急停", "緊急停止", "緊急煞車", "全部急停", "全部立刻停", "全部馬上停",
    "全部停下", "全部停下來", "全部停止", "全體停止", "全體急停",
    "estop", "e-stop", "emergency stop", "halt", "stop all",
}
EMERGENCY_STOP_SELF_PHRASES = {
    "馬上停", "立刻停", "快停", "停下來", "停下", "停止", "煞車", "剎車", "別動", "不要動", "stop",
}
CANCEL_ALL_PHRASES = {
    "全部取消", "取消全部", "取消全部任務", "取消所有任務", "cancel all", "abort",
}
COMPOUND_BLOCK_TOKENS = (
    "然後", "接著", "之後", "最後", "再", "如果", "繼續", "恢復", "掃", "拖", "清", "搬", "查",
)


def _clean_short(text: str) -> str:
    return re.sub(r"[\s！!。\.，,？?、~～]+", " ", (text or "").strip().lower()).strip()


def split_multi_commands(raw_text: str) -> List[str]:
    """Split multi-command batch inputs separated by newlines, semicolons (; / ；), or '||'.

    Strips optional list prefixes like '1. ', '2、', '- '. Single-sentence commands without
    batch separators remain untouched.
    """
    if not raw_text:
        return []
    parts = re.split(r"(?:\r?\n|[;；]+|\|\|)+", raw_text)
    out: List[str] = []
    for part in parts:
        cleaned = re.sub(r"^\s*(?:\d+[\.\)、\)]\s*|[-•*]\s+)", "", part).strip()
        if cleaned:
            out.append(cleaned)
    return out


def detect_safety_fast_path(user_text: str) -> Optional[str]:
    """Return 'emergency_stop_all', 'emergency_stop_self', or 'cancel_all' for urgent phrases."""
    cleaned = _clean_short(user_text)
    if not cleaned or len(cleaned) > 18:
        return None
    compact = cleaned.replace(" ", "")
    if any(tok in compact for tok in COMPOUND_BLOCK_TOKENS):
        return None
    if cleaned in EMERGENCY_STOP_ALL_PHRASES or compact in EMERGENCY_STOP_ALL_PHRASES:
        return "emergency_stop_all"
    if cleaned in EMERGENCY_STOP_SELF_PHRASES or compact in EMERGENCY_STOP_SELF_PHRASES:
        return "emergency_stop_self"
    if cleaned in CANCEL_ALL_PHRASES or compact in CANCEL_ALL_PHRASES:
        return "cancel_all"
    return None


@dataclass
class LLMResponse:
    parsed: Dict[str, Any]
    raw_text: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    model: str


class LocalLLMError(RuntimeError):
    """Raised when the local LLM server is unreachable or returns malformed output."""


class LocalLLMClient:
    """Zero-dependency HTTP client for Ollama native /api/chat & OpenAI-compatible endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "gemma3:4b",
        provider: str = "ollama",
        temperature: float = 0.1,
        num_ctx: int = 4096,
        num_predict: int = 512,
        repeat_penalty: float = 1.15,
        keep_alive: str = "20m",
        timeout_sec: float = 60.0,
        api_key: str = "",
    ):
        self.base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
        self.model = (model or "gemma3:4b").strip()
        self.provider = (provider or "ollama").strip().lower()
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.num_predict = int(num_predict)
        self.repeat_penalty = float(repeat_penalty)
        self.keep_alive = keep_alive
        self.timeout_sec = float(timeout_sec)
        self.api_key = api_key

    def _http_json(
        self,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = None
        method = "GET"
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            method = "POST"
        req = url_request.Request(url, data=data, headers=headers, method=method)
        try:
            with url_request.urlopen(req, timeout=timeout or self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except url_error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:260]
            except Exception:
                pass
            raise LocalLLMError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except url_error.URLError as exc:
            raise LocalLLMError(f"無法連線至本機語言模型伺服器 ({self.base_url})：{exc.reason}") from exc
        except TimeoutError as exc:
            raise LocalLLMError(f"本地語言模型推論逾時 ({timeout or self.timeout_sec:.0f}s)") from exc
        except json.JSONDecodeError as exc:
            raise LocalLLMError(f"模型伺服器回傳非合法 JSON：{exc}") from exc

    def check_health(self, timeout: float = 2.5) -> Dict[str, Any]:
        if self.provider == "ollama":
            try:
                data = self._http_json(f"{self.base_url}/api/tags", timeout=timeout)
                models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
                found = any(m == self.model or m.split(":")[0] == self.model for m in models)
                return {
                    "online": True,
                    "provider": "ollama",
                    "base_url": self.base_url,
                    "model": self.model,
                    "model_available": found,
                    "available_models": models,
                    "error": "" if found else f"模型 {self.model} 尚未下載（可用：{models}）",
                }
            except LocalLLMError as exc:
                return {
                    "online": False,
                    "provider": "ollama",
                    "base_url": self.base_url,
                    "model": self.model,
                    "model_available": False,
                    "available_models": [],
                    "error": str(exc),
                }
        try:
            data = self._http_json(f"{self.base_url}/v1/models", timeout=timeout)
            models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            return {
                "online": True,
                "provider": "openai_compat",
                "base_url": self.base_url,
                "model": self.model,
                "model_available": (not models) or (self.model in models),
                "available_models": models,
                "error": "",
            }
        except LocalLLMError as exc:
            return {
                "online": False,
                "provider": "openai_compat",
                "base_url": self.base_url,
                "model": self.model,
                "model_available": False,
                "available_models": [],
                "error": str(exc),
            }

    def set_model(self, new_model: str) -> str:
        old = self.model
        self.model = new_model.strip()
        return old

    def unload(self, model_name: Optional[str] = None) -> bool:
        """Immediately evict an Ollama model from RAM/VRAM (`keep_alive: 0`)."""
        if self.provider != "ollama":
            return False
        target = (model_name or self.model).strip()
        if not target or target == "rule":
            return False
        try:
            self._http_json(
                f"{self.base_url}/api/chat",
                payload={"model": target, "keep_alive": 0, "messages": []},
                timeout=8.0,
            )
            return True
        except LocalLLMError:
            return False

    def warmup(self, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.monotonic()
        msgs: List[Dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": "ready?"})
        if self.provider == "ollama":
            payload = {
                "model": self.model,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"num_predict": 1, "num_ctx": self.num_ctx},
                "messages": msgs,
            }
            self._http_json(f"{self.base_url}/api/chat", payload=payload, timeout=60.0)
        else:
            payload = {"model": self.model, "max_tokens": 1, "messages": msgs}
            self._http_json(f"{self.base_url}/v1/chat/completions", payload=payload, timeout=60.0)
        return {"ok": True, "warmup_ms": int((time.monotonic() - t0) * 1000)}

    @staticmethod
    def _extract_json(raw_text: str) -> Dict[str, Any]:
        text = raw_text.strip()
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end + 1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        raise LocalLLMError(f"無法解析模型輸出 JSON：{raw_text[:200]}")

    def chat_structured(self, messages: List[Dict[str, str]], json_schema: Dict[str, Any]) -> LLMResponse:
        t0 = time.monotonic()
        if self.provider == "ollama":
            payload: Dict[str, Any] = {
                "model": self.model,
                "stream": False,
                "keep_alive": self.keep_alive,
                "format": json_schema,
                "options": {
                    "temperature": self.temperature,
                    "repeat_penalty": self.repeat_penalty,
                    "num_ctx": self.num_ctx,
                    "num_predict": self.num_predict,
                },
                "messages": messages,
            }
            data = self._http_json(f"{self.base_url}/api/chat", payload=payload)
            raw = str(data.get("message", {}).get("content", "")).strip()
            p_tok = int(data.get("prompt_eval_count", 0) or 0)
            c_tok = int(data.get("eval_count", 0) or 0)
        else:
            payload = {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.num_predict,
                "response_format": {"type": "json_object"},
                "messages": messages,
            }
            data = self._http_json(f"{self.base_url}/v1/chat/completions", payload=payload)
            choices = data.get("choices") or []
            if not choices:
                raise LocalLLMError("OpenAI-compatible 端點回傳空白 choices")
            raw = str(choices[0].get("message", {}).get("content", "")).strip()
            usage = data.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0) or 0)
            c_tok = int(usage.get("completion_tokens", 0) or 0)
        ms = int((time.monotonic() - t0) * 1000)
        return LLMResponse(
            parsed=self._extract_json(raw),
            raw_text=raw,
            latency_ms=ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=self.model,
        )


AGENT_TOOLS = (
    "inspect_world",
    "find_dirtiest_zone",
    "find_nearest_dirty_zone",
    "find_best_robot",
    "clean_zone",
    "clear_obstacles",
    "avoid_obstacle",
    "navigate_to_cell",
    "forbid_zone",
    "unforbid_zone",
    "schedule_clean",
    "cancel_task",
    "set_policy",
    "control_robot",
    "clarify",
)

SENSING_GATED_TOOLS = {"find_dirtiest_zone", "find_nearest_dirty_zone", "find_best_robot"}


def agent_plan_schema(known_zones: Optional[List[str]] = None) -> Dict[str, Any]:
    """GBNF JSON schema with maxItems=5 to prevent small-model runaway generation."""
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "plan": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": list(AGENT_TOOLS)},
                        "args": {"type": "object"},
                    },
                    "required": ["action", "args"],
                },
            },
            "reply": {"type": "string"},
        },
        "required": ["thought", "plan", "reply"],
    }


AGENT_SYSTEM_PROMPT_TMPL = """你是賣場清潔機器人機隊的「閉環 AI 代理人」，透過工具觀測真實世界狀態、規劃並派工給機隊（S1/S2 掃地機、M1 拖地機、A1 障礙排除機）。
你只能輸出合法 JSON：{"thought":"簡短繁中推理","plan":[{"action":"工具名","args":{...}}],"reply":"給使用者的繁中回覆"}。
全部完成或無須呼叫工具時輸出 plan: [] 並在 reply 簡潔總結。

可用區域：%s
可用工具：
1. 唯讀感測（需依結果決策時請先單獨呼叫，不要在同輪盲猜後續派工）：
   - inspect_world({"topic":"summary"|"dirt"|"energy"|"tasks"|"crowd"|"policies","zone":可選})
   - find_dirtiest_zone({"kind":"any"|"dry"|"wet"|"mixed"})  找出目前已知最髒的區域
   - find_nearest_dirty_zone({"kind":"any"|"dry"|"wet"|"mixed"})  找出離目前機器人最近且有髒污的區域
   - find_best_robot({"role":"sweeper"|"mopper"|"arm","zone":可選})  找出最健康且電量最足的機器人
2. 清潔與派工控制：
   - clean_zone({"zone":區域名或null,"mode":"sweep"|"mop"|"sweep_then_mop","who":"self"|"all","parallel":false,"prioritize":false})
     （乾垃圾=sweep；液體/濕=mop；打翻飲料/混合/清理=sweep_then_mop；說「這裡/這邊」時 zone=null）
   - clear_obstacles({"zone":區域名或null,"who":"self"|"all"})  派 A1 搬除紙箱/推車/棧板（電線不可搬）
   - avoid_obstacle({"object":"cable"|"box"|"cart"|"pallet"})  新增避讓規則
   - navigate_to_cell({"x":整數,"y":整數,"clean_around":true|false})  前往指定地圖格座標
   - forbid_zone({"zone":區域名}) / unforbid_zone({"zone":區域名})  設定或解除臨時施工禁區
   - schedule_clean({"zone":區域名或null,"mode":"sweep"|"mop"|"sweep_then_mop","delay_s":秒數})  延後預約清潔
   - cancel_task({"zone":可選區域名,"who":"self"|"all"})  取消任務
   - set_policy({"path_planner":"whca"|"reactive","global_planner":"astar"|"dijkstra"|"wastar","local_controller":"pure_pursuit"|"dwb","patrol_policy":"adaptive"|"round_robin","dispatch_policy":"smart"|"manhattan","tandem_follow":true|false,"people":true|false,"crowd_avoid":true|false,"self_heal":true|false})
   - control_robot({"action":"stop"|"resume"|"dock","who":"self"|"all"})
   - clarify({"question":"請問是指哪個區域？","pending_action":"clean_zone"|"clear_obstacles"|"forbid_zone","mode":可選})

重要原則：
- 遇到「最髒的區域」「離我最近的液體」「電量最高的掃地機」等需查詢狀態的指令，先呼叫對應感測工具，讀取觀測結果後下一輪再派工。
- 若上一輪工具回傳 ok=false（如區域未標註、被設為禁區、機器人異常），請依觀測原因嘗試閉環自癒重規劃或誠實回報。
- 只執行使用者要求的動作，切勿無故加上 stop 或多餘工具。"""


def _normalize_plan(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = parsed.get("plan")
    steps: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            act = str(item.get("action") or "").strip()
            if not act or act == "final_answer":
                continue
            args = item.get("args")
            if not isinstance(args, dict):
                args = {k: v for k, v in item.items() if k not in ("action", "args")}
            steps.append({"action": act, "args": args})
    return steps


class FleetToolExecutor:
    """Whitelisted sensing and actuation tools backed by Console + Simulation."""

    def __init__(self, console, lock_factory: Callable[[], Any] = nullcontext):
        self.console = console
        self._lock_factory = lock_factory

    def compact_world_summary(self, rid: str, heard_zone: str) -> str:
        with self._lock_factory():
            c = self.console
            sim = c.sim
            r = sim.robot(rid)
            robots = [
                f"{x.id}({x.role[0].upper()},{x.control_mode[0].upper()},bat={x.battery:.0f}%,"
                f"pos={list(x.pos)},st={x.fault or x.state})"
                for x in sim.robots
            ]
            dirty_by_z: Dict[str, int] = {}
            for cell in c.known_dirt:
                z = c.zone_of(cell)
                dirty_by_z[z] = dirty_by_z.get(z, 0) + 1
            summary = {
                "heard_by": rid,
                "heard_role": r.role if r else "sweeper",
                "heard_zone": heard_zone,
                "known_dirt": dirty_by_z,
                "forbidden_zones": sorted(c.forbidden_zones),
                "policies": {
                    "path": sim.path_planner,
                    "global": sim.global_planner,
                    "patrol": c.patrol_policy,
                    "dispatch": c.dispatch_policy,
                    "tandem": c.tandem_follow,
                },
                "robots": robots,
            }
            if rid in c.dialog_pending:
                summary["pending_clarify"] = c.dialog_pending[rid]
            return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))

    def execute(
        self,
        action: str,
        args: Dict[str, Any],
        rid: str,
        heard_zone: str,
        heard_cell: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        handler = getattr(self, f"_tool_{action}", None)
        if handler is None:
            return {"ok": False, "error": f"不支援的工具：{action}"}
        try:
            with self._lock_factory():
                return handler(args or {}, rid, heard_zone, heard_cell)
        except Exception as exc:
            return {"ok": False, "error": f"工具 {action} 例外：{exc}"}

    # ---- Read-only sensing tools ----

    def _tool_inspect_world(self, args, rid, heard_zone, heard_cell):
        topic = str(args.get("topic") or "summary")
        zone = args.get("zone")
        if zone:
            zone = resolve_zone(str(zone), extra_zones=self.console.zones) or zone
        if topic == "policies":
            sim = self.console.sim
            pol = {
                "path_planner": sim.path_planner,
                "global_planner": sim.global_planner,
                "local_controller": sim.local_controller,
                "patrol_policy": self.console.patrol_policy,
                "dispatch_policy": self.console.dispatch_policy,
                "tandem_follow": self.console.tandem_follow,
                "self_heal": self.console.self_heal,
                "people": sim.people.enabled,
            }
            msg = (f"目前策略：避碰={pol['path_planner']}、全域={pol['global_planner']}、"
                   f"巡邏={pol['patrol_policy']}、派工={pol['dispatch_policy']}、"
                   f"掃拖跟隨={'開' if pol['tandem_follow'] else '關'}")
            return {"ok": True, "topic": "policies", "policies": pol, "message": msg}
        ans = self.console._answer_query(topic, zone)
        return {"ok": True, "topic": topic, "zone": zone, "message": ans}

    def _tool_find_dirtiest_zone(self, args, rid, heard_zone, heard_cell):
        kind = str(args.get("kind") or "any").lower()
        c = self.console
        counts: Dict[str, int] = {}
        kinds_by_z: Dict[str, Dict[str, int]] = {}
        for cell, info in c.known_dirt.items():
            lbl = info["label"]
            if kind != "any" and lbl != kind:
                continue
            z = c.zone_of(cell)
            if z not in c.zones or z in c.forbidden_zones:
                continue
            counts[z] = counts.get(z, 0) + 1
            kinds_by_z.setdefault(z, {})
            kinds_by_z[z][lbl] = kinds_by_z[z].get(lbl, 0) + 1
        if not counts:
            # Fallback to historical heatmap hotspot if no currently known dirt
            if c.zone_dirt_hits:
                ranked_hist = sorted(
                    ((z, n) for z, n in c.zone_dirt_hits.items() if z in c.zones and z not in c.forbidden_zones),
                    key=lambda x: -x[1],
                )
                if ranked_hist:
                    top_z, top_n = ranked_hist[0]
                    return {
                        "ok": True,
                        "source": "heatmap_history",
                        "dirtiest_zone": top_z,
                        "count": 0,
                        "historical_hits": top_n,
                        "recommended_mode": "sweep_then_mop",
                        "message": f"目前沒有已知現存髒污；依歷史熱區統計最常出現髒污的是 {top_z}（累計 {top_n} 格）",
                    }
            return {"ok": False, "error": "目前沒有發現任何待清理髒污"}
        ranked = sorted(counts.items(), key=lambda x: -x[1])
        top_z, top_n = ranked[0]
        kmap = kinds_by_z[top_z]
        has_dry = kmap.get("dry", 0) + kmap.get("mixed", 0) > 0
        has_wet = kmap.get("wet", 0) + kmap.get("mixed", 0) > 0
        rec_mode = "sweep_then_mop" if (has_dry and has_wet) else ("mop" if has_wet else "sweep")
        return {
            "ok": True,
            "source": "live_known_dirt",
            "dirtiest_zone": top_z,
            "count": top_n,
            "breakdown": kmap,
            "recommended_mode": rec_mode,
            "ranking": [{"zone": z, "count": n} for z, n in ranked[:3]],
            "message": f"最髒區域為 {top_z}（{top_n} 格，建議模式 {rec_mode}）",
        }

    def _tool_find_nearest_dirty_zone(self, args, rid, heard_zone, heard_cell):
        kind = str(args.get("kind") or "any").lower()
        target_rid = str(args.get("robot_id") or rid)
        c = self.console
        r = c.sim.robot(target_rid) or c.sim.robot(rid)
        pos = r.pos if r else (heard_cell or (0, 0))
        by_z: Dict[str, Tuple[int, int, Dict[str, int]]] = {}
        for cell, info in c.known_dirt.items():
            lbl = info["label"]
            if kind != "any" and lbl != kind:
                continue
            z = c.zone_of(cell)
            if z not in c.zones or z in c.forbidden_zones:
                continue
            dist = abs(cell[0] - pos[0]) + abs(cell[1] - pos[1])
            prev = by_z.get(z)
            if prev is None:
                by_z[z] = (dist, 1, {lbl: 1})
            else:
                kmap = dict(prev[2])
                kmap[lbl] = kmap.get(lbl, 0) + 1
                by_z[z] = (min(prev[0], dist), prev[1] + 1, kmap)
        if not by_z:
            return {"ok": False, "error": f"目前沒有已知的{kind}待清理髒污"}
        ranked = sorted(by_z.items(), key=lambda x: x[1][0])
        near_z, (dist, cnt, kmap) = ranked[0]
        has_dry = kmap.get("dry", 0) + kmap.get("mixed", 0) > 0
        has_wet = kmap.get("wet", 0) + kmap.get("mixed", 0) > 0
        rec_mode = "sweep_then_mop" if (has_dry and has_wet) else ("mop" if has_wet else "sweep")
        return {
            "ok": True,
            "robot": target_rid,
            "nearest_zone": near_z,
            "distance_m": round(dist * 0.5, 1),
            "count": cnt,
            "recommended_mode": rec_mode,
            "ranking": [{"zone": z, "distance_m": round(v[0] * 0.5, 1), "count": v[1]} for z, v in ranked[:3]],
            "message": f"離 {target_rid} 最近的髒污區域為 {near_z}（約 {dist * 0.5:.1f} m，{cnt} 格）",
        }

    def _tool_find_best_robot(self, args, rid, heard_zone, heard_cell):
        role = str(args.get("role") or "sweeper").lower()
        zone = args.get("zone")
        c = self.console
        cands = [r for r in c.sim.robots if r.role == role and r.fault is None and r.id not in c.faulted]
        if not cands:
            return {"ok": False, "error": f"目前沒有健康的 {role} 機器人可用"}
        z_center = None
        if zone and zone in c.zones:
            x0, y0, x1, y1 = c.zones[zone]
            z_center = ((x0 + x1) * 0.5, (y0 + y1) * 0.5)

        def score(r):
            dist = (abs(r.pos[0] - z_center[0]) + abs(r.pos[1] - z_center[1])) if z_center else 0.0
            return r.battery - dist * 0.6 - (30.0 if r.control_mode == "teleop" else 0.0)

        ranked = sorted(cands, key=score, reverse=True)
        best = ranked[0]
        return {
            "ok": True,
            "best_robot": best.id,
            "battery": round(best.battery, 1),
            "pos": list(best.pos),
            "candidates": [{"id": r.id, "battery": round(r.battery, 1), "state": r.state} for r in ranked],
            "message": f"最佳 {role} 為 {best.id}（電量 {best.battery:.0f}%）",
        }

    # ---- Actuation tools ----

    def _tool_clean_zone(self, args, rid, heard_zone, heard_cell):
        zone = args.get("zone")
        if zone is not None:
            zone = resolve_zone(str(zone), extra_zones=self.console.zones) or str(zone)
        mode = str(args.get("mode") or "sweep_then_mop")
        if mode not in ("sweep", "mop", "sweep_then_mop"):
            mode = "sweep_then_mop"
        who = "all" if args.get("who") == "all" else "self"
        target_rid = str(args.get("robot_id") or rid)
        if not self.console.sim.robot(target_rid):
            target_rid = rid
        # Check forbidden zone conflict so agent can observe & re-plan
        eff_zone = zone or heard_zone
        if eff_zone in self.console.forbidden_zones:
            return {
                "ok": False,
                "error": f"{eff_zone} 目前設為臨時施工禁區，無法進入清潔（可先呼叫 unforbid_zone 解除或改派其他區域）",
                "zone": eff_zone,
            }
        # Agent takeover interlock: ensure target robot is in AUTO mode when commanded
        r_obj = self.console.sim.robot(target_rid)
        if r_obj and r_obj.control_mode == "teleop" and who == "self":
            self.console.sim.set_control_mode(target_rid, "auto")
        step = {"action": "prioritize" if args.get("prioritize") else "clean_zone", "zone": zone, "mode": mode}
        plan = {"steps": [step], "parallel": bool(args.get("parallel", False)), "who": who}
        reply = self.console._apply_plan(plan, target_rid, heard_zone, heard_cell, emit_chat=False)
        if "還沒有" in reply or "不確定" in reply:
            return {"ok": False, "error": reply, "zone": eff_zone}
        return {"ok": True, "zone": eff_zone, "mode": mode, "who": who, "message": reply}

    def _tool_clear_obstacles(self, args, rid, heard_zone, heard_cell):
        zone = args.get("zone")
        if zone is not None:
            zone = resolve_zone(str(zone), extra_zones=self.console.zones) or str(zone)
        who = "all" if args.get("who") == "all" else "self"
        plan = {"steps": [{"action": "clear_obstacles", "zone": zone}], "parallel": False, "who": who}
        reply = self.console._apply_plan(plan, rid, heard_zone, heard_cell, emit_chat=False)
        return {"ok": True, "zone": zone or heard_zone, "message": reply}

    def _tool_avoid_obstacle(self, args, rid, heard_zone, heard_cell):
        obj = str(args.get("object") or "cable")
        plan = {"steps": [{"action": "avoid", "object": obj}], "parallel": False, "who": "all"}
        reply = self.console._apply_plan(plan, rid, heard_zone, heard_cell, emit_chat=False)
        return {"ok": True, "object": obj, "message": reply}

    def _tool_navigate_to_cell(self, args, rid, heard_zone, heard_cell):
        if "x" not in args or "y" not in args:
            return {"ok": False, "error": "缺少座標參數 x 與 y"}
        try:
            x, y = int(round(float(args["x"]))), int(round(float(args["y"])))
        except (TypeError, ValueError):
            return {"ok": False, "error": "座標 x, y 必須為數字"}
        target_rid = str(args.get("robot_id") or rid)
        clean_around = bool(args.get("clean_around", False))
        ok, msg = self.console.sim.goto_cell(target_rid, (x, y), clean_around=clean_around)
        return {"ok": ok, "robot": target_rid, "cell": [x, y], "message": msg, **({} if ok else {"error": msg})}

    def _tool_forbid_zone(self, args, rid, heard_zone, heard_cell):
        zone = args.get("zone") or heard_zone
        zone = resolve_zone(str(zone), extra_zones=self.console.zones) or str(zone)
        if zone not in self.console.zones:
            return {"ok": False, "error": f"找不到區域「{zone}」"}
        self.console.add_forbidden_rect(zone, self.console.zones[zone])
        return {"ok": True, "zone": zone, "message": f"已將{zone}設為臨時禁區，全體機器人會繞開"}

    def _tool_unforbid_zone(self, args, rid, heard_zone, heard_cell):
        zone = args.get("zone") or heard_zone
        zone = resolve_zone(str(zone), extra_zones=self.console.zones) or str(zone)
        ok = self.console.remove_forbidden_rect(zone)
        return {
            "ok": ok,
            "zone": zone,
            "message": f"已解除{zone}的臨時禁區" if ok else f"{zone}目前沒有設定臨時禁區",
            **({} if ok else {"error": f"{zone}目前沒有設定臨時禁區"}),
        }

    def _tool_schedule_clean(self, args, rid, heard_zone, heard_cell):
        zone = args.get("zone")
        if zone is not None:
            zone = resolve_zone(str(zone), extra_zones=self.console.zones) or str(zone)
        mode = str(args.get("mode") or "sweep_then_mop")
        delay_s = max(1, min(3600, int(args.get("delay_s", 30) or 30)))
        plan = {
            "steps": [{"action": "schedule", "zone": zone, "mode": mode, "delay_s": delay_s}],
            "parallel": False,
            "who": "self",
        }
        reply = self.console._apply_plan(plan, rid, heard_zone, heard_cell, emit_chat=False)
        return {"ok": True, "zone": zone or heard_zone, "delay_s": delay_s, "message": reply}

    def _tool_cancel_task(self, args, rid, heard_zone, heard_cell):
        zone = args.get("zone")
        if zone is not None:
            zone = resolve_zone(str(zone), extra_zones=self.console.zones) or str(zone)
        who = "all" if args.get("who") == "all" else "self"
        plan = {"steps": [{"action": "cancel_task", "zone": zone}], "parallel": False, "who": who}
        reply = self.console._apply_plan(plan, rid, heard_zone, heard_cell, emit_chat=False)
        return {"ok": True, "message": reply}

    def _tool_set_policy(self, args, rid, heard_zone, heard_cell):
        applied = self.console.apply_policy_updates(args)
        if not applied:
            return {"ok": False, "error": "未指定任何有效的策略或演算法參數"}
        parts = [f"{k}={v}" for k, v in applied.items()]
        return {"ok": True, "applied": applied, "message": "已即時切換系統策略：" + "、".join(parts)}

    def _tool_control_robot(self, args, rid, heard_zone, heard_cell):
        act = str(args.get("action") or "stop").lower()
        if act not in ("stop", "resume", "dock"):
            return {"ok": False, "error": f"不支援的控制動作：{act}"}
        who = "all" if args.get("who") == "all" else "self"
        target_rid = str(args.get("robot_id") or rid)
        plan = {"steps": [{"action": act}], "parallel": False, "who": who}
        reply = self.console._apply_plan(plan, target_rid, heard_zone, heard_cell, emit_chat=False)
        return {"ok": True, "action": act, "who": who, "message": reply}

    def _tool_clarify(self, args, rid, heard_zone, heard_cell):
        q = str(args.get("question") or "請問是指哪一個區域？")
        self.console.dialog_pending[rid] = {
            "action": "clarify",
            "question": q,
            "pending_action": args.get("pending_action", "clean_zone"),
            "mode": args.get("mode", "sweep_then_mop"),
        }
        return {"ok": True, "clarify": True, "message": q}


class FleetAgentEngine:
    """Closed-loop Plan -> Execute -> Observe -> Re-Plan agent engine."""

    def __init__(
        self,
        llm_client: LocalLLMClient,
        tools: FleetToolExecutor,
        max_rounds: int = 4,
    ):
        self.llm_client = llm_client
        self.tools = tools
        self.max_rounds = int(max_rounds)

    def _system_prompt(self) -> str:
        known_zones = list(dict.fromkeys([*ZONES, *self.tools.console.zones]))
        return AGENT_SYSTEM_PROMPT_TMPL % "、".join(known_zones)

    def run_llm_mission(
        self,
        user_text: str,
        rid: str,
        heard_zone: str,
        heard_cell: Optional[Tuple[int, int]],
        cancel_event: threading.Event,
        emit: Callable[[str, Dict[str, Any]], None],
        set_state: Callable[[str, str], None],
        resume_note: str = "",
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run a multi-round closed-loop mission against Ollama / OpenAI-compatible LLM."""
        t0 = time.monotonic()
        known_zones = list(dict.fromkeys([*ZONES, *self.tools.console.zones]))
        schema = agent_plan_schema(known_zones)
        messages: List[Dict[str, str]] = [{"role": "system", "content": self._system_prompt()}]
        if history:
            for turn in history[-4:]:
                role = "user" if turn.get("from") == "user" else "assistant"
                messages.append({"role": role, "content": str(turn.get("text", ""))})

        state_json = self.tools.compact_world_summary(rid, heard_zone)
        resume_line = f"\n續接未完成任務（切換模型前已完成：{resume_note}，請勿重複執行）：" if resume_note else ""
        messages.append({
            "role": "user",
            "content": f"指令：{user_text}{resume_line}\n即時世界狀態：{state_json}",
        })

        steps_trace: List[Dict[str, Any]] = []
        last_plan_sig: Optional[str] = None
        repeat_count = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0

        for round_idx in range(1, self.max_rounds + 1):
            if cancel_event.is_set():
                msg = "任務已於規劃階段中止"
                emit("aborted", {"step": round_idx, "message": msg})
                return {"ok": False, "aborted": True, "reply": msg, "steps": steps_trace}

            set_state("THINKING", f"Round {round_idx}/{self.max_rounds} ({self.llm_client.model}) 規劃中…")
            resp = self.llm_client.chat_structured(messages, schema)
            total_prompt_tokens += resp.prompt_tokens
            total_completion_tokens += resp.completion_tokens

            if cancel_event.is_set():
                msg = "任務在等待模型規劃時已被中止"
                emit("aborted", {"step": round_idx, "message": msg})
                return {"ok": False, "aborted": True, "reply": msg, "steps": steps_trace}

            parsed = resp.parsed
            thought = str(parsed.get("thought") or "").strip()
            plan = _normalize_plan(parsed)
            reply_text = str(parsed.get("reply") or "").strip()
            preview = [f'{p["action"]}({json.dumps(p["args"], ensure_ascii=False)})' for p in plan]

            emit("thought", {
                "step": round_idx,
                "thought": thought,
                "plan_preview": preview,
                "latency_ms": resp.latency_ms,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "model": resp.model,
            })
            messages.append({"role": "assistant", "content": resp.raw_text})

            if not plan:
                final_reply = reply_text or thought or "任務已完成。"
                total_ms = int((time.monotonic() - t0) * 1000)
                return {
                    "ok": True,
                    "reply": final_reply,
                    "steps": steps_trace,
                    "total_ms": total_ms,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "model": resp.model,
                }

            plan_sig = json.dumps(plan, sort_keys=True, ensure_ascii=False)
            if plan_sig == last_plan_sig:
                repeat_count += 1
            else:
                last_plan_sig = plan_sig
                repeat_count = 0
            if repeat_count >= 2:
                nudge = "系統護欄：你已重複輸出相同計畫，請改換恢復策略或輸出 plan=[] 並在 reply 誠實說明。"
                emit("observation", {"step": round_idx, "action": "guardrail", "result": {"ok": False, "error": nudge}})
                messages.append({"role": "user", "content": nudge})
                continue

            round_obs: List[Dict[str, Any]] = []
            had_failure = False
            sensing_replan = False
            clarify_done = False

            for sub_idx, item in enumerate(plan, start=1):
                if cancel_event.is_set():
                    msg = "任務執行途中已被中止"
                    emit("aborted", {"step": round_idx, "message": msg})
                    return {"ok": False, "aborted": True, "reply": msg, "steps": steps_trace}

                action = item["action"]
                args = item["args"]
                lbl = f"{round_idx}.{sub_idx}" if len(plan) > 1 else str(round_idx)
                emit("tool_call", {"step": lbl, "action": action, "args": args})
                set_state("ACTING", f"Step {lbl}: {action}")

                obs = self.tools.execute(action, args, rid, heard_zone, heard_cell)
                emit("observation", {"step": lbl, "action": action, "result": obs})
                steps_trace.append({"step": lbl, "action": action, "args": args, "observation": obs})
                round_obs.append({"action": action, "args": args, "result": obs})

                if obs.get("clarify"):
                    clarify_done = True
                    break
                if not obs.get("ok"):
                    had_failure = True
                    break
                if action in SENSING_GATED_TOOLS and sub_idx < len(plan):
                    sensing_replan = True
                    break

            if clarify_done:
                q_reply = round_obs[-1]["result"].get("message", "請問是指哪一個區域？")
                return {
                    "ok": True,
                    "reply": q_reply,
                    "steps": steps_trace,
                    "total_ms": int((time.monotonic() - t0) * 1000),
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "model": resp.model,
                    "keep_clarify": True,
                }

            # Fast completion: if single-round actuation all succeeded and wasn't pure sensing lookup
            pure_sensing = all(o["action"] in SENSING_GATED_TOOLS for o in round_obs)
            if not had_failure and not sensing_replan and not pure_sensing and reply_text:
                return {
                    "ok": True,
                    "reply": reply_text,
                    "steps": steps_trace,
                    "total_ms": int((time.monotonic() - t0) * 1000),
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "model": resp.model,
                }

            obs_json = json.dumps(round_obs, ensure_ascii=False, separators=(",", ":"))
            if had_failure:
                nxt = (
                    f"本輪執行觀測含失敗（已中斷後續計畫）：{obs_json}\n"
                    "請依失敗原因進行閉環自癒重規劃（例如解除禁區、切換演算法、改派健康機器人或調整目標）；"
                    "若無法恢復請輸出 plan=[] 並在 reply 誠實回報。"
                )
            elif sensing_replan or pure_sensing:
                nxt = (
                    f"已完成即時感測查詢：{obs_json}\n"
                    f"請務必根據上述觀測到的實際數據對照原指令「{user_text}」執行下一步派工；"
                    "若原指令只是單純查詢，請輸出 plan=[] 並在 reply 簡潔總結查詢結果。"
                )
            else:
                nxt = (
                    f"本輪動作已全數執行完成：{obs_json}\n"
                    f"若原指令「{user_text}」已完成請輸出 plan=[] 並在 reply 用繁體中文簡潔總結。"
                )
            messages.append({"role": "user", "content": nxt})

        fallback_reply = (steps_trace[-1]["observation"].get("message") if steps_trace else "") or "已完成任務。"
        return {
            "ok": True,
            "reply": fallback_reply,
            "steps": steps_trace,
            "total_ms": int((time.monotonic() - t0) * 1000),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "model": self.llm_client.model,
        }


class AgentController:
    """Manages local LLM hot-switching, FIFO command queue, safety fast-path, and trace history."""

    def __init__(self, console, planner_cfg: Optional[Dict[str, Any]] = None):
        cfg = planner_cfg or {}
        self.console = console
        backend = str(cfg.get("backend", "rule")).strip().lower()
        provider = str(cfg.get("provider", "ollama")).strip().lower()
        model = str(cfg.get("model", "gemma3:4b")).strip()
        url = str(cfg.get("url", "http://127.0.0.1:11434")).strip()
        timeout = float(cfg.get("timeout", 60))
        api_key = str(cfg.get("api_key", "")).strip()

        self.active_model = model if backend in ("ollama", "openai_compat") else "rule"
        self.auto_clear_context = bool(cfg.get("auto_clear_context", True))
        self.llm_client = LocalLLMClient(
            base_url=url,
            model=model,
            provider=provider if backend != "ollama" else "ollama",
            timeout_sec=timeout,
            api_key=api_key,
        )
        self._sim_lock: Any = None  # injected by Runner / Bridge when running under HTTP server
        self.tools = FleetToolExecutor(console, lock_factory=self._acquire_sim_lock)
        self.engine = FleetAgentEngine(self.llm_client, self.tools, max_rounds=4)

        self._state_lock = threading.Lock()
        self._agent_state = "READY"
        self._agent_detail = f"目前模型：{self.active_model}"
        self._llm_health: Dict[str, Any] = {
            "online": False,
            "provider": self.llm_client.provider,
            "base_url": self.llm_client.base_url,
            "model": self.active_model,
            "model_available": self.active_model == "rule",
            "available_models": [],
            "error": "",
        }
        self._last_latency_ms = 0
        self._completed_count = 0

        self._events: Deque[Dict[str, Any]] = deque(maxlen=250)
        self._traces: Dict[str, Dict[str, Any]] = {}
        self._trace_order: Deque[str] = deque(maxlen=80)

        self._model_switch_lock = threading.Lock()
        self._queue_cond = threading.Condition()
        self._queue: Deque[Dict[str, Any]] = deque()
        self._active_cmd: Optional[Dict[str, Any]] = None
        self._active_cancel: Optional[threading.Event] = None
        self._switching_model = False
        self._cancel_epoch = 0
        self._shutdown = threading.Event()
        self._worker_started = False

    def bind_sim_lock(self, lock) -> None:
        self._sim_lock = lock
        self._ensure_worker_started()

    def _acquire_sim_lock(self):
        return self._sim_lock if self._sim_lock is not None else nullcontext()

    def _ensure_worker_started(self) -> None:
        with self._state_lock:
            if self._worker_started:
                return
            self._worker_started = True
        threading.Thread(target=self._queue_worker_loop, daemon=True, name="agent-queue").start()
        if self.active_model != "rule":
            threading.Thread(target=self._startup_health_probe, daemon=True, name="agent-health").start()

    def _startup_health_probe(self) -> None:
        health = self.llm_client.check_health(timeout=2.5)
        with self._state_lock:
            self._llm_health = health
            if health.get("online") and health.get("model_available"):
                self._agent_state = "READY"
                self._agent_detail = f"本地模型 {self.active_model} 已就緒"
            elif self.active_model != "rule":
                self._agent_state = "OFFLINE"
                self._agent_detail = health.get("error") or "Ollama 未連線（自動退回規則引擎）"

    def _set_state(self, state: str, detail: str = "") -> None:
        with self._state_lock:
            self._agent_state = state
            self._agent_detail = detail

    def _emit(self, mission_id: str, ev_type: str, fields: Dict[str, Any]) -> None:
        ev = {
            "mission_id": mission_id,
            "timestamp": round(time.time(), 3),
            "tick": self.console.tick,
            "type": ev_type,
            **fields,
        }
        if ev_type == "thought" and fields.get("latency_ms"):
            with self._state_lock:
                self._last_latency_ms = int(fields["latency_ms"])
        with self._state_lock:
            self._events.append(ev)
            tr = self._traces.get(mission_id)
            if tr is not None:
                tr["events"].append(ev)
                if ev_type == "final_answer":
                    tr["reply"] = fields.get("reply", "")
                    tr["total_ms"] = fields.get("total_ms", 0)
                    tr["model"] = fields.get("model", tr.get("model"))
                    tr["fast_path"] = bool(fields.get("fast_path", False))
                    tr["context_cleared"] = bool(fields.get("context_cleared", False))
                    tr["prompt_tokens"] = int(fields.get("prompt_tokens", 0) or 0)
                    tr["completion_tokens"] = int(fields.get("completion_tokens", 0) or 0)

    def _init_trace(self, mission_id: str, rid: str, text: str, model: str) -> None:
        with self._state_lock:
            self._traces[mission_id] = {
                "mission_id": mission_id,
                "robot": rid,
                "text": text,
                "model": model,
                "events": [],
                "reply": "",
                "total_ms": 0,
                "fast_path": False,
                "context_cleared": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
            self._trace_order.append(mission_id)
            while len(self._traces) > 80:
                old = self._trace_order.popleft()
                self._traces.pop(old, None)

    def record_self_heal(self, title: str, detail: str, robot: Optional[str] = None) -> None:
        """Record an autonomous closed-loop self-healing recovery event into the Agent timeline."""
        mid = f"heal-{uuid.uuid4().hex[:5]}"
        self._emit(mid, "self_heal", {"title": title, "message": detail, "robot": robot})

    # ---- Safety Fast-Path & Human Override ----

    def handle_safety_fast_path(self, rid: str, text: str, action: str) -> Dict[str, Any]:
        """Execute urgent stop/cancel in <10ms bypassing the LLM completely."""
        t0 = time.perf_counter()
        mid = uuid.uuid4().hex[:8]
        self._init_trace(mid, rid, text, "safety-fast-path")
        self._emit(mid, "mission_start", {"robot": rid, "text": text, "model": "safety-fast-path"})
        self._emit(mid, "thought", {
            "step": 1,
            "thought": f"偵測到緊急安全指令「{text}」，跳過 LLM 立即走 <10ms 安全快速通道",
            "plan_preview": [action],
            "latency_ms": 0,
            "fast_path": True,
        })
        self._emit(mid, "tool_call", {"step": 1, "action": action, "args": {"robot": rid}, "fast_path": True})

        if action == "emergency_stop_all":
            self.abort_all(reason=f"語音安全快道（{text}）", emit_event=False)
            for r in self.console.sim.robots:
                r.teleop_vel = (0.0, 0.0)
                r.path = []
                r.follow_target = None
                self.console._hold(r.id, go_home=False)
            reply = "已立即緊急停止全體機隊並清空佇列（0ms 安全快道）。"
            self.console._log("dispatch", f"🛑 {rid} 觸發 0ms 緊急安全快道：「{text}」→ 全體煞停")
        elif action == "emergency_stop_self":
            self.abort_all(reason=f"{rid} 緊急停機", robot_id=rid, emit_event=False)
            r = self.console.sim.robot(rid)
            if r:
                r.teleop_vel = (0.0, 0.0)
                r.path = []
                r.follow_target = None
            self.console._hold(rid, go_home=False)
            reply = "收到，我原地停下。"
            self.console._log("dispatch", f"🛑 {rid} 觸發 0ms 安全快道：「{text}」→ 原地停下待命")
        else:  # cancel_all
            self.abort_all(reason=f"語音全部取消（{text}）", emit_event=False)
            msg = self.console._cancel_tasks(None, None)
            reply = f"已清空指令佇列；{msg}。"

        ms = round((time.perf_counter() - t0) * 1000, 2)
        self._emit(mid, "observation", {"step": 1, "action": action, "result": {"ok": True, "message": reply}, "fast_path": True})
        self._emit(mid, "final_answer", {
            "step": 1,
            "reply": reply,
            "total_ms": ms,
            "model": "safety-fast-path",
            "fast_path": True,
            "context_cleared": True,
        })
        self.console._say(rid, reply, meta={"mission_id": mid, "model": "safety-fast-path", "ms": ms, "fast_path": True})
        return {"ok": True, "mission_id": mid, "reply": reply, "fast_path": True, "ms": ms}

    def on_human_override(self, rid: str, reason: str = "人工接管") -> None:
        had, dropped = self.abort_all(reason=f"{rid} {reason}", robot_id=rid, emit_event=False)
        if had or dropped:
            self._emit("guardrail", "aborted", {
                "robot": rid,
                "message": f"偵測到 {rid} {reason}，已自動中止進行中任務並清空 {dropped} 筆排隊指令",
            })

    def abort_all(self, reason: str = "使用者手動中止", robot_id: Optional[str] = None, emit_event: bool = True) -> Tuple[bool, int]:
        with self._queue_cond:
            self._cancel_epoch += 1
            dropped = 0
            if robot_id is None:
                dropped = len(self._queue)
                self._queue.clear()
                had_active = self._active_cmd is not None
                if self._active_cmd is not None:
                    self._active_cmd["_interrupted_for_model_switch"] = False
                if self._active_cancel is not None:
                    self._active_cancel.set()
            else:
                kept = deque()
                for it in self._queue:
                    if it["robot"] == robot_id:
                        dropped += 1
                    else:
                        kept.append(it)
                self._queue = kept
                had_active = bool(self._active_cmd and self._active_cmd["robot"] == robot_id)
                if had_active:
                    self._active_cmd["_interrupted_for_model_switch"] = False
                    if self._active_cancel is not None:
                        self._active_cancel.set()
            self._queue_cond.notify_all()
        if emit_event:
            extra = f"，並清空 {dropped} 筆排隊指令" if dropped else ""
            self._emit("cancel", "aborted", {"message": f"⏹ {reason}{extra}"})
            self._set_state("READY", "已中止任務並清空佇列")
        return had_active, dropped

    # ---- Command submission & FIFO queue ----

    def submit(
        self,
        rid: str,
        raw_text: str,
        cell: Tuple[int, int],
        zone: str,
        source: str = "voice",
        force_batch: bool = False,
    ) -> Dict[str, Any]:
        """Submit single or multi-command input (supports safety fast-path & FIFO queue)."""
        commands = split_multi_commands(raw_text) if (force_batch or any(sep in raw_text for sep in ("\n", ";", "；", "||"))) else [raw_text.strip()]
        commands = [c for c in commands if c]
        if not commands:
            return {"ok": False, "error": "empty"}

        # Check <10ms Safety Fast-Path for standalone urgent commands
        if len(commands) == 1:
            fast = detect_safety_fast_path(commands[0])
            if fast:
                return self.handle_safety_fast_path(rid, commands[0], fast)

        # Synchronous direct execution when using pure Rule engine and queue is idle (deterministic tests!)
        if self.active_model == "rule" and not self._switching_model and len(commands) == 1 and not self._queue and self._active_cmd is None:
            return self._execute_rule_command(rid, commands[0], cell, zone)

        # Multi-command batch or async LLM -> enqueue into FIFO queue
        self._ensure_worker_started()
        added = []
        with self._queue_cond:
            was_busy = (self._active_cmd is not None) or bool(self._queue)
            for cmd in commands:
                item = {
                    "id": uuid.uuid4().hex[:6],
                    "robot": rid,
                    "text": cmd,
                    "cell": tuple(cell),
                    "zone": zone,
                    "source": source,
                }
                self._queue.append(item)
                added.append(item)
            self._queue_cond.notify_all()

        if len(added) > 1 or was_busy:
            preview = " → ".join(f"{i + 1}. {it['text']}" for i, it in enumerate(added))
            self._emit("queue", "system", {
                "robot": rid,
                "message": f"📥 已加入 FIFO 指令佇列（{len(added)} 筆，依序執行）：{preview}",
            })
        elif self.active_model != "rule":
            self.console._log("llm", f"送交 {self.active_model} 閉環代理人規劃中…")
            self.console._say(rid, "收到，讓我想一下…", meta={"pending": True, "model": self.active_model})
        return {"ok": True, "queued": len(added), "items": [{"id": x["id"], "text": x["text"]} for x in added]}

    def remove_queue_item(self, item_id: str) -> bool:
        removed = ""
        with self._queue_cond:
            new_q: Deque[Dict[str, Any]] = deque()
            for it in self._queue:
                if it["id"] == item_id and not removed:
                    removed = it["text"]
                else:
                    new_q.append(it)
            self._queue = new_q
        if removed:
            self._emit("queue", "system", {"message": f"已從佇列移除：{removed}"})
            return True
        return False

    def clear_queue(self) -> int:
        with self._queue_cond:
            n = len(self._queue)
            self._queue.clear()
        self._emit("queue", "system", {"message": f"🧹 已清空待執行佇列（移除 {n} 筆）"})
        return n

    # ---- Rule-based closed-loop execution (also emits full reasoning trace!) ----

    def _execute_rule_command(self, rid: str, text: str, cell: Tuple[int, int], zone: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        mid = uuid.uuid4().hex[:8]
        self._init_trace(mid, rid, text, "rule")
        self._emit(mid, "mission_start", {"robot": rid, "text": text, "model": "rule"})

        # Check sensing-gated natural phrases in rule mode too (e.g. "清最髒的區域", "清最近的液體", "去座標(10,12)")
        sensing_result = self._try_rule_sensing_or_policy(mid, rid, text, cell, zone)
        if sensing_result is not None:
            ms = round((time.perf_counter() - t0) * 1000, 2)
            reply = sensing_result["reply"]
            cleared = self.auto_clear_context and not sensing_result.get("keep_clarify")
            self._emit(mid, "final_answer", {
                "step": sensing_result.get("steps", 1),
                "reply": reply,
                "total_ms": ms,
                "model": "rule",
                "context_cleared": cleared,
            })
            self.console._say(rid, reply, meta={"mission_id": mid, "model": "rule", "ms": ms, "context_cleared": cleared})
            with self._state_lock:
                self._completed_count += 1
            return {"ok": True, "mission_id": mid, "reply": reply, "ms": ms}

        # Standard RulePlanner path (100% compatible with existing tests & phrases)
        from .planner import RulePlanner
        from .robots import ROLE_LABEL

        r = self.console.sim.robot(rid)
        role = r.role if r else "sweeper"
        history = [] if (self.auto_clear_context and rid not in self.console.dialog_pending) else [
            m for m in self.console.chat if m["robot"] == rid
        ][-4:]
        context = {
            "robot_zone": zone,
            "heard_by": rid,
            "heard_by_role": ROLE_LABEL[role],
            "zones": list(self.console.zones),
            "pending_clarify": self.console.dialog_pending.get(rid),
            "history": history,
        }
        plan = RulePlanner().plan(text, context)
        preview = [f'{s["action"]}({json.dumps({k: v for k, v in s.items() if k != "action"}, ensure_ascii=False)})' for s in plan["steps"]]
        ms_plan = round((time.perf_counter() - t0) * 1000, 2)
        self._emit(mid, "thought", {
            "step": 1,
            "thought": f"規則引擎解析指令「{text}」→ {len(plan['steps'])} 個步驟",
            "plan_preview": preview,
            "latency_ms": ms_plan,
            "model": "rule",
        })
        for idx, st in enumerate(plan["steps"], start=1):
            self._emit(mid, "tool_call", {"step": idx, "action": st["action"], "args": {k: v for k, v in st.items() if k != "action"}})

        reply = self.console._apply_plan(plan, rid, zone, tuple(cell), emit_chat=False)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        self._emit(mid, "observation", {"step": 1, "action": "apply_plan", "result": {"ok": bool(plan["steps"]), "message": reply}})
        cleared = self.auto_clear_context and rid not in self.console.dialog_pending
        self._emit(mid, "final_answer", {
            "step": 1,
            "reply": reply,
            "total_ms": ms,
            "model": "rule",
            "context_cleared": cleared,
        })
        self.console._say(rid, reply, meta={"mission_id": mid, "model": "rule", "ms": ms, "context_cleared": cleared})
        with self._state_lock:
            self._completed_count += 1
        return {"ok": True, "mission_id": mid, "reply": reply, "ms": ms}

    def _try_rule_sensing_or_policy(self, mid: str, rid: str, text: str, cell: Tuple[int, int], zone: str) -> Optional[Dict[str, Any]]:
        """Handle sensing-gated spatial reasoning, custom coordinates, and live policy switches in rule mode."""
        # 1. Custom coordinate Click-to-Go via voice: "前往座標 (10, 12)" / "導航到 (10, 12)"
        coord_m = re.search(r"(?:座標|位置|去|前往|導航到)\s*[（(]?\s*(\d+)\s*[,，\s]\s*(\d+)\s*[）)]?", text)
        if coord_m:
            x, y = int(coord_m.group(1)), int(coord_m.group(2))
            clean_around = any(k in text for k in ("清", "掃", "拖", "打掃"))
            self._emit(mid, "thought", {"step": 1, "thought": f"偵測到自訂地圖格座標 ({x}, {y})，派發點對點導航", "plan_preview": [f"navigate_to_cell({x},{y})"], "latency_ms": 0, "model": "rule"})
            self._emit(mid, "tool_call", {"step": 1, "action": "navigate_to_cell", "args": {"x": x, "y": y, "clean_around": clean_around}})
            obs = self.tools.execute("navigate_to_cell", {"x": x, "y": y, "clean_around": clean_around}, rid, zone, cell)
            self._emit(mid, "observation", {"step": 1, "action": "navigate_to_cell", "result": obs})
            return {"reply": obs.get("message") or obs.get("error", "導航失敗"), "steps": 1}

        # 2. Live algorithm / policy switching via voice
        pol: Dict[str, Any] = {}
        low = text.lower()
        if any(k in text for k in ("切換", "切到", "切為", "改用", "改成", "換成", "換為", "開啟", "打開", "關閉", "停用", "啟用")):
            if "whca" in low or "時空協同" in text:
                pol["path_planner"] = "whca"
            elif "reactive" in low or "單步反應" in text:
                pol["path_planner"] = "reactive"
            if "dijkstra" in low:
                pol["global_planner"] = "dijkstra"
            elif "wastar" in low or "加權" in text:
                pol["global_planner"] = "wastar"
            elif "a*" in low or "astar" in low:
                pol["global_planner"] = "astar"
            if "dwb" in low:
                pol["local_controller"] = "dwb"
            elif "pure" in low or "前視點" in text:
                pol["local_controller"] = "pure_pursuit"
            if "熱區" in text or "ucb" in low or "自適應巡邏" in text:
                pol["patrol_policy"] = "adaptive"
            elif "輪詢" in text or "固定巡邏" in text:
                pol["patrol_policy"] = "round_robin"
            if "曼哈頓" in text:
                pol["dispatch_policy"] = "manhattan"
            elif "智慧派工" in text or "實際路程" in text:
                pol["dispatch_policy"] = "smart"
            if any(k in text for k in ("掃拖跟隨", "跟隨模式", "編隊跟隨", "tandem")):
                pol["tandem_follow"] = not any(k in text for k in ("關", "停用", "取消"))
            if "顧客模擬" in text:
                pol["people"] = not any(k in text for k in ("關", "停用"))
            if "自癒" in text:
                pol["self_heal"] = not any(k in text for k in ("關", "停用"))
        if pol:
            self._emit(mid, "thought", {"step": 1, "thought": f"偵測到系統演算法／策略切換指令：{pol}", "plan_preview": [f"set_policy({json.dumps(pol, ensure_ascii=False)})"], "latency_ms": 0, "model": "rule"})
            self._emit(mid, "tool_call", {"step": 1, "action": "set_policy", "args": pol})
            obs = self.tools.execute("set_policy", pol, rid, zone, cell)
            self._emit(mid, "observation", {"step": 1, "action": "set_policy", "result": obs})
            return {"reply": obs.get("message", "已切換策略。"), "steps": 1}

        # 3. Sensing-gated spatial reasoning: "清理最髒的區域" / "找最近的液體去拖"
        is_dirtiest = any(k in text for k in ("最髒", "髒污最多", "垃圾最多"))
        is_nearest = any(k in text for k in ("最近", "離我最近")) and any(k in text for k in ("髒", "垃圾", "水", "液體", "掃", "拖", "清"))
        if is_dirtiest or is_nearest:
            kind = "wet" if any(k in text for k in ("水", "濕", "液體", "拖")) else ("dry" if any(k in text for k in ("乾", "紙屑", "灰塵")) else "any")
            sense_tool = "find_dirtiest_zone" if is_dirtiest else "find_nearest_dirty_zone"
            self._emit(mid, "thought", {
                "step": 1,
                "thought": f"感測閘控：先呼叫 {sense_tool}(kind={kind}) 讀取即時地圖髒污分佈再決定派工",
                "plan_preview": [f"{sense_tool}({kind})"],
                "latency_ms": 0,
                "model": "rule",
            })
            self._emit(mid, "tool_call", {"step": 1, "action": sense_tool, "args": {"kind": kind}})
            obs1 = self.tools.execute(sense_tool, {"kind": kind}, rid, zone, cell)
            self._emit(mid, "observation", {"step": 1, "action": sense_tool, "result": obs1})
            if not obs1.get("ok"):
                return {"reply": obs1.get("error", "目前沒有找到符合條件的髒污區域。"), "steps": 1}
            target_zone = obs1.get("dirtiest_zone") or obs1.get("nearest_zone")
            # Determine if user also wants to clean it or only query
            wants_clean = any(k in text for k in ("清", "掃", "拖", "打掃", "處理", "去"))
            if not wants_clean:
                return {"reply": obs1["message"], "steps": 1}
            mode = "mop" if "拖" in text and "掃" not in text else ("sweep" if "掃" in text and "拖" not in text else obs1.get("recommended_mode", "sweep_then_mop"))
            self._emit(mid, "thought", {
                "step": 2,
                "thought": f"依據實測結果鎖定「{target_zone}」，派發 {mode} 清潔任務",
                "plan_preview": [f'clean_zone("{target_zone}", "{mode}")'],
                "latency_ms": 0,
                "model": "rule",
            })
            self._emit(mid, "tool_call", {"step": 2, "action": "clean_zone", "args": {"zone": target_zone, "mode": mode}})
            obs2 = self.tools.execute("clean_zone", {"zone": target_zone, "mode": mode}, rid, zone, cell)
            self._emit(mid, "observation", {"step": 2, "action": "clean_zone", "result": obs2})
            return {"reply": f"{obs1['message']}；{obs2.get('message', '')}", "steps": 2}

        return None

    # ---- Background FIFO Worker ----

    def _queue_worker_loop(self) -> None:
        while not self._shutdown.is_set():
            with self._queue_cond:
                while not self._shutdown.is_set() and (not self._queue or self._switching_model):
                    self._queue_cond.wait(timeout=0.4)
                if self._shutdown.is_set():
                    break
                if not self._queue or self._switching_model:
                    continue
                item = self._queue.popleft()
                cancel_ev = threading.Event()
                start_epoch = self._cancel_epoch
                self._active_cmd = item
                self._active_cancel = cancel_ev

            rid = item["robot"]
            text = item["text"]
            cell = item["cell"]
            zone = item["zone"]
            resume_note = str(item.get("resume_note") or "")
            mission_res: Dict[str, Any] = {}

            try:
                was_rule = (self.active_model == "rule")
                if was_rule:
                    with self._acquire_sim_lock():
                        mission_res = self._execute_rule_command(rid, text, cell, zone)
                else:
                    mid = uuid.uuid4().hex[:8]
                    self._init_trace(mid, rid, text, self.active_model)
                    self._emit(mid, "mission_start", {"robot": rid, "text": text, "model": self.active_model})

                    def _emit_cb(ev_type: str, fields: Dict[str, Any], _mid=mid, _it=item) -> None:
                        if ev_type in ("aborted", "error") and _it.get("_interrupted_for_model_switch"):
                            return
                        self._emit(_mid, ev_type, fields)

                    with self._acquire_sim_lock():
                        history = [] if (self.auto_clear_context and rid not in self.console.dialog_pending) else [
                            m for m in self.console.chat if m["robot"] == rid and not (m.get("meta") or {}).get("pending")
                        ][-4:]

                    try:
                        mission_res = self.engine.run_llm_mission(
                            user_text=text,
                            rid=rid,
                            heard_zone=zone,
                            heard_cell=cell,
                            cancel_event=cancel_ev,
                            emit=_emit_cb,
                            set_state=self._set_state,
                            resume_note=resume_note,
                            history=history,
                        )
                    except LocalLLMError as exc:
                        if item.get("_interrupted_for_model_switch"):
                            mission_res = {"ok": False, "aborted": True}
                        else:
                            self._emit(mid, "system", {"message": f"本地模型失敗（{exc}），自動降級改用規則引擎完成任務"})
                            with self._acquire_sim_lock():
                                self.console._log("llm", f"{self.active_model} 不可用（{exc}），自動降級改用規則引擎")
                                mission_res = self._execute_rule_command(rid, text, cell, zone)
                    else:
                        if mission_res.get("ok"):
                            cleared = self.auto_clear_context and not mission_res.get("keep_clarify")
                            reply = mission_res.get("reply", "已完成。")
                            self._emit(mid, "final_answer", {
                                "step": len(mission_res.get("steps") or []),
                                "reply": reply,
                                "total_ms": mission_res.get("total_ms", 0),
                                "model": mission_res.get("model", self.active_model),
                                "prompt_tokens": mission_res.get("prompt_tokens", 0),
                                "completion_tokens": mission_res.get("completion_tokens", 0),
                                "context_cleared": cleared,
                            })
                            with self._acquire_sim_lock():
                                self.console._say(rid, reply, meta={
                                    "mission_id": mid,
                                    "model": mission_res.get("model", self.active_model),
                                    "ms": mission_res.get("total_ms", 0),
                                    "prompt_tokens": mission_res.get("prompt_tokens", 0),
                                    "completion_tokens": mission_res.get("completion_tokens", 0),
                                    "context_cleared": cleared,
                                })
                                self.console._log("llm", f"{self.active_model} 閉環完成（{mission_res.get('total_ms', 0)} ms）：{reply[:80]}")
                            self._set_state("READY", f"已完成：{reply[:40]}")
            except Exception as exc:
                self._emit("err", "error", {"message": f"代理人執行例外：{exc}"})
                self._set_state("ERROR", str(exc))
            finally:
                requeued = False
                with self._queue_cond:
                    was_switch = bool(item.pop("_interrupted_for_model_switch", False))
                    hard_cancel = (self._cancel_epoch != start_epoch) or self._shutdown.is_set()
                    if was_switch and not hard_cancel and not mission_res.get("ok"):
                        done_steps = [
                            f'{s["action"]}({json.dumps(s["args"], ensure_ascii=False)})'
                            for s in (mission_res.get("steps") or [])
                            if isinstance(s, dict) and s.get("observation", {}).get("ok")
                        ]
                        if done_steps:
                            prev_n = str(item.get("resume_note") or "").strip()
                            joined = "、".join(done_steps)
                            item["resume_note"] = f"{prev_n}、{joined}" if prev_n else joined
                        self._queue.appendleft(item)
                        requeued = True
                    elif not was_rule:
                        with self._state_lock:
                            self._completed_count += 1
                    self._active_cmd = None
                    self._active_cancel = None
                    pending_left = len(self._queue)
                    self._queue_cond.notify_all()

                if requeued:
                    self._emit("model", "system", {
                        "message": f"⏸️ 切換模型已暫停未完成指令「{text}」並保留於佇列首位，切換完成後自動續跑",
                    })
                elif pending_left > 0 and not cancel_ev.is_set() and not self._shutdown.is_set():
                    if self.auto_clear_context:
                        self._emit("queue", "system", {
                            "message": f"🧹 已自動清除上一筆指令上下文，接著執行佇列下一筆（尚餘 {pending_left} 筆）…",
                        })
                    time.sleep(0.15)

    # ---- Live Model Hot-Switching ----

    def refresh_models(self) -> Dict[str, Any]:
        health = self.llm_client.check_health(timeout=3.0)
        with self._state_lock:
            self._llm_health = health
            if self.active_model == "rule":
                self._agent_state = "READY"
            elif health.get("online") and health.get("model_available"):
                self._agent_state = "READY"
                self._agent_detail = f"本地模型 {self.active_model} 已就緒"
            else:
                self._agent_state = "OFFLINE"
                self._agent_detail = health.get("error") or "本機 Ollama 未連線"
        avail = list(health.get("available_models") or [])
        self._emit("model", "system", {
            "message": f"🔄 已更新本機模型清單（共 {len(avail)} 個 Ollama 模型 + rule）：{', '.join(avail) or '僅 rule 可用'}",
        })
        return self.status_snapshot()

    def switch_model(self, target_model: str, background: bool = True) -> Dict[str, Any]:
        target = str(target_model or "").strip()
        if not target:
            return {"ok": False, "error": "請指定模型名稱"}
        if target == "__REFRESH__":
            return {"ok": True, "status": self.refresh_models()}
        if background and target != "rule":
            self._ensure_worker_started()
            threading.Thread(target=self._do_switch_model, args=(target,), daemon=True).start()
            return {"ok": True, "switching": True, "target": target}
        return self._do_switch_model(target)

    def _do_switch_model(self, target: str) -> Dict[str, Any]:
        with self._model_switch_lock:
            old = self.active_model
            if target == "rule":
                with self._queue_cond:
                    self._switching_model = True
                    if self._active_cmd is not None:
                        self._active_cmd["_interrupted_for_model_switch"] = True
                    if self._active_cancel is not None:
                        self._active_cancel.set()
                    self._queue_cond.notify_all()
                if old != "rule":
                    self.llm_client.unload(old)
                self.active_model = "rule"
                with self._acquire_sim_lock():
                    from .planner import RulePlanner
                    self.console.planner = RulePlanner()
                    self.console._log("llm", f"🔄 即時切換模型：{old} → rule（規則引擎，0ms 零延遲）")
                self._set_state("READY", "已切換至 rule 規則引擎（無須外部模型）")
                self._emit("model", "system", {"message": f"✅ 模型切換完成：{old} → rule（規則引擎）"})
                with self._queue_cond:
                    self._switching_model = False
                    pending = len(self._queue)
                    self._queue_cond.notify_all()
                if pending:
                    self._emit("model", "system", {"message": f"▶️ 正以 rule 自動接續完成未完成之 {pending} 筆佇列任務"})
                return {"ok": True, "model": "rule"}

            health = self.llm_client.check_health(timeout=3.5)
            avail = list(health.get("available_models") or [])
            with self._state_lock:
                self._llm_health = health
            if not health.get("online"):
                err = health.get("error") or "本機 Ollama 伺服器未啟動"
                self._set_state("OFFLINE", err)
                self._emit("model", "error", {"message": f"切換模型失敗：{err}"})
                return {"ok": False, "error": err}
            if avail and target not in avail:
                matches = [m for m in avail if m.split(":")[0] == target]
                if len(matches) == 1:
                    target = matches[0]
                else:
                    msg = f"找不到模型「{target}」（可用：{', '.join(avail)}）"
                    self._emit("model", "error", {"message": msg})
                    return {"ok": False, "error": msg}

            # Gracefully pause active mission & keep it at front of FIFO queue
            with self._queue_cond:
                self._switching_model = True
                if self._active_cmd is not None:
                    self._active_cmd["_interrupted_for_model_switch"] = True
                if self._active_cancel is not None:
                    self._active_cancel.set()
                self._queue_cond.notify_all()
                deadline = time.monotonic() + 5.0
                while self._active_cmd is not None and time.monotonic() < deadline:
                    self._queue_cond.wait(timeout=0.15)

            try:
                self._set_state("SWITCHING_MODEL", f"正在切換模型：{old} → {target}（卸載舊模型釋放記憶體）…")
                self._emit("model", "system", {"message": f"🔄 即時切換本地語言模型：{old} → {target} …"})
                if old and old != "rule" and old != target:
                    self.llm_client.unload(old)
                self.llm_client.set_model(target)
                self.active_model = target
                with self._acquire_sim_lock():
                    from .planner import OllamaPlanner
                    self.console.planner = OllamaPlanner(target, self.llm_client.base_url, self.llm_client.timeout_sec)
                    self.console._log("llm", f"🔄 即時切換模型：{old} → {target}")
                new_h = self.llm_client.check_health(timeout=3.0)
                with self._state_lock:
                    self._llm_health = new_h
                    self._last_latency_ms = 0
                self._set_state("WARMING_UP", f"預熱新模型 {target} KV-Cache…")
                try:
                    wres = self.llm_client.warmup(system_prompt=self.engine._system_prompt())
                    wms = wres.get("warmup_ms", 0)
                    self._set_state("READY", f"已切換至 {target}（預熱 {wms} ms）")
                    self._emit("model", "system", {"message": f"✅ 模型切換完成：{target}（預熱 {wms / 1000:.1f}s）"})
                except Exception as exc:
                    self._set_state("READY", f"已切換至 {target}")
                    self._emit("model", "system", {"message": f"✅ 已切換至 {target}（預熱略過：{exc}）"})
            finally:
                with self._queue_cond:
                    self._switching_model = False
                    pending = len(self._queue)
                    self._queue_cond.notify_all()
                if pending:
                    self._emit("model", "system", {
                        "message": f"▶️ 模型切換就緒，正以 {self.active_model} 自動接續完成未完成之 {pending} 筆任務！",
                    })
            return {"ok": True, "model": self.active_model}

    # ---- Snapshots for Dashboard & API ----

    def status_snapshot(self) -> Dict[str, Any]:
        with self._queue_cond:
            active = (
                {k: v for k, v in self._active_cmd.items() if not k.startswith("_")}
                if self._active_cmd
                else None
            )
            pending = [{k: v for k, v in it.items() if not k.startswith("_")} for it in self._queue]
            switching = self._switching_model
        with self._state_lock:
            avail = list(self._llm_health.get("available_models") or [])
            return {
                "state": self._agent_state,
                "detail": self._agent_detail,
                "model": self.active_model,
                "provider": self.llm_client.provider,
                "llm_online": bool(self._llm_health.get("online", False)),
                "model_available": self.active_model == "rule" or bool(self._llm_health.get("model_available", False)),
                "available_models": avail,
                "switching": switching,
                "last_latency_ms": self._last_latency_ms,
                "auto_clear_context": self.auto_clear_context,
                "active_command": active,
                "queue": pending,
                "queue_length": len(pending),
                "completed_count": self._completed_count,
            }

    def events_snapshot(self) -> List[Dict[str, Any]]:
        with self._state_lock:
            return list(self._events)[-60:]

    def traces_snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._state_lock:
            # Return latest 30 mission traces so UI can render collapsible reasoning inside chat
            keys = list(self._trace_order)[-30:]
            return {k: self._traces[k] for k in keys if k in self._traces}
