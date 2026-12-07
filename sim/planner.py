"""Task planners for the console: turn a spoken command into a structured plan.

Every planner returns the same JSON shape, so the backend is chosen in config.toml and can be
swapped without touching the dispatcher:

    {"steps": [{"action": "clean_zone", "zone": "生鮮區", "mode": "sweep_then_mop"},
               {"action": "avoid", "object": "cable"},
               {"action": "clear_obstacles", "zone": "貨架B區"},
               {"action": "query_status", "topic": "summary"},
               {"action": "cancel_task", "zone": "收銀區"},
               {"action": "schedule", "zone": "入口", "mode": "mop", "delay_s": 30},
               {"action": "forbid_zone", "zone": "促銷區"},
               {"action": "dock"}],
     "parallel": false,
     "who": "self"}          # self = only the robot that heard it; all = the whole fleet

The LLM only plans. It never drives motors; A* / WHCA* and the robots' controllers do the moving.
Supports multi-turn dialog context (clarifying ambiguous targets) and dynamic custom zone names.
"""
from __future__ import annotations

import json
import re
import urllib.request

from .world import OBSTACLE_KINDS, ZONES, find_zones, resolve_zone

ACTIONS = {
    "clean_zone", "avoid", "clear_obstacles", "dock", "stop", "resume",
    "query_status", "cancel_task", "prioritize", "schedule",
    "forbid_zone", "unforbid_zone", "clarify",
}
MODES = {"sweep", "mop", "sweep_then_mop"}
QUERY_TOPICS = {"summary", "dirt", "energy", "tasks", "crowd"}

OBJECT_WORDS = {
    "電線": "cable", "延長線": "cable", "線材": "cable",
    "紙箱": "box", "箱子": "box",
    "推車": "cart", "購物車": "cart", "棧板": "pallet",
}

CN_NUM = {"零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
          "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _parse_delay_seconds(text):
    """Extract delay in seconds from phrases like '30秒後', '5分鐘後', '十分鐘後'."""
    m = re.search(r"(\d+)\s*(秒鐘?|分鐘?|分)", text)
    if m:
        val = int(m.group(1))
        return val * 60 if "分" in m.group(2) else val
    m2 = re.search(r"([一二兩三四五六七八九十]+)\s*(秒鐘?|分鐘?|分)", text)
    if m2:
        tok = m2.group(1)
        if tok == "十":
            val = 10
        elif tok.startswith("十") and len(tok) == 2:
            val = 10 + CN_NUM.get(tok[1], 0)
        elif tok.endswith("十") and len(tok) == 2:
            val = CN_NUM.get(tok[0], 1) * 10
        elif len(tok) == 3 and tok[1] == "十":
            val = CN_NUM.get(tok[0], 1) * 10 + CN_NUM.get(tok[2], 0)
        else:
            val = CN_NUM.get(tok, 1)
        return val * 60 if "分" in m2.group(2) else val
    return None


def validate(data, known_zones=None):
    """Keep only steps the dispatcher understands; map zone aliases to canonical or custom names."""
    extra = list(known_zones or ())
    valid_zones = set(ZONES) | set(extra)
    steps = []
    for s in (data or {}).get("steps", []):
        a = s.get("action")
        if a not in ACTIONS:
            continue
        step = {"action": a}
        if a in ("clean_zone", "clear_obstacles", "cancel_task", "prioritize", "schedule",
                 "forbid_zone", "unforbid_zone", "query_status"):
            zone = s.get("zone")
            if zone is not None:
                step["zone"] = zone if zone in valid_zones else resolve_zone(zone or "", extra_zones=extra)
            elif a in ("clean_zone", "clear_obstacles", "schedule"):
                step["zone"] = None
        if a in ("clean_zone", "schedule"):
            step["mode"] = s.get("mode") if s.get("mode") in MODES else "sweep_then_mop"
        if a == "prioritize" and s.get("mode") in MODES:
            step["mode"] = s["mode"]
        if a == "schedule":
            delay = s.get("delay_s", 30)
            try:
                step["delay_s"] = max(1, min(3600, int(delay)))
            except (TypeError, ValueError):
                step["delay_s"] = 30
        if a == "avoid":
            obj = s.get("object")
            step["object"] = obj if obj in OBSTACLE_KINDS else OBJECT_WORDS.get(obj, obj)
        if a == "query_status":
            topic = s.get("topic")
            step["topic"] = topic if topic in QUERY_TOPICS else "summary"
        if a == "clarify":
            step["question"] = str(s.get("question") or "請問是指哪一個區域？")
            if s.get("pending_action") in ("clean_zone", "clear_obstacles", "forbid_zone"):
                step["pending_action"] = s["pending_action"]
            if s.get("mode") in MODES:
                step["mode"] = s["mode"]
        steps.append(step)
    who = "all" if (data or {}).get("who") == "all" else "self"
    return {"steps": steps, "parallel": bool((data or {}).get("parallel")), "who": who}


class RulePlanner:
    """Keyword & multi-turn planner. No model needed; also the fallback when the LLM is unreachable."""

    name = "rule"
    synchronous = True

    def plan(self, text, context=None):
        context = context or {}
        extra_zones = list(context.get("zones") or ())
        pending = context.get("pending_clarify")

        # Multi-turn follow-up resolution: if the robot asked "which zone?" last turn
        if pending:
            z_reply = find_zones(text, extra_zones=extra_zones)
            if z_reply:
                pa = pending.get("pending_action", "clean_zone")
                step = {"action": pa, "zone": z_reply[0]}
                if pa == "clean_zone":
                    step["mode"] = pending.get("mode", "sweep_then_mop")
                return validate({"steps": [step], "parallel": False, "who": "self"}, extra_zones)
            if any(k in text for k in ("這裡", "這邊", "這附近")):
                pa = pending.get("pending_action", "clean_zone")
                step = {"action": pa, "zone": None}
                if pa == "clean_zone":
                    step["mode"] = pending.get("mode", "sweep_then_mop")
                return validate({"steps": [step], "parallel": False, "who": "self"}, extra_zones)

        steps, last_zone = [], None
        for clause in re.split(r"[，,。；;！!？?\n]|然後|接著|之後|最後|再來", text):
            clause = clause.strip()
            if not clause:
                continue
            zones = find_zones(clause, extra_zones=extra_zones) or ([last_zone] if last_zone else [None])
            last_zone = zones[-1]

            # Status queries
            if any(k in clause for k in ("進度", "狀態", "哪裡還沒", "哪裡髒", "還有多少", "剩多少電",
                                         "電量", "水箱", "集塵", "報告", "統計", "人多", "擁擠")):
                topic = "summary"
                if any(k in clause for k in ("電量", "剩多少電", "水箱", "水量", "集塵")):
                    topic = "energy"
                elif any(k in clause for k in ("哪裡還沒", "哪裡髒", "還有多少髒", "髒污")):
                    topic = "dirt"
                elif any(k in clause for k in ("任務", "在做什麼", "忙什麼")):
                    topic = "tasks"
                elif any(k in clause for k in ("人多", "擁擠", "顧客", "人潮")):
                    topic = "crowd"
                st = {"action": "query_status", "topic": topic}
                if zones[0]:
                    st["zone"] = zones[0]
                steps.append(st)
                continue

            # Temporary no-go / restricted zone
            if ((any(k in clause for k in ("解除", "取消", "撤銷")) and any(k in clause for k in ("禁區", "封閉")))
                    or ("開放" in clause and zones[0])):
                for z in zones:
                    if z:
                        steps.append({"action": "unforbid_zone", "zone": z})
                continue
            if any(k in clause for k in ("圍起來", "施工禁區", "設為禁區", "封閉", "禁止進入", "列為禁區")):
                if zones[0] is None:
                    steps.append({"action": "clarify", "question": "請問要把哪個區域設為臨時禁區？",
                                  "pending_action": "forbid_zone"})
                else:
                    for z in zones:
                        steps.append({"action": "forbid_zone", "zone": z})
                continue

            # Cancel tasks
            if any(k in clause for k in ("取消", "不用掃", "不用拖", "不要掃", "不要拖", "先不用", "撤銷")):
                st = {"action": "cancel_task"}
                if zones[0]:
                    st["zone"] = zones[0]
                steps.append(st)
                continue

            # Avoid obstacle kind
            if any(k in clause for k in ("避開", "小心", "注意", "不要碰", "別碰", "繞過", "繞開")):
                objs = [v for k, v in OBJECT_WORDS.items() if k in clause]
                steps.append({"action": "avoid", "object": objs[0] if objs else "unknown"})
                continue

            # Clear obstacles
            if any(k in clause for k in ("搬開", "移開", "搬走", "挪開", "擋路", "清除障礙", "障礙物")):
                if zones[0] is None and any(k in clause for k in ("那邊", "那裡")):
                    steps.append({"action": "clarify", "question": "請問要搬移哪個區域的障礙物？",
                                  "pending_action": "clear_obstacles"})
                else:
                    steps += [{"action": "clear_obstacles", "zone": z} for z in zones]
                continue

            # Dock / stop / resume
            if any(k in clause for k in ("回充", "充電", "收工", "待命", "回去")):
                steps.append({"action": "dock"})
                continue
            if any(k in clause for k in ("停下", "停止", "暫停", "別動", "不要動", "等一下")) and not _parse_delay_seconds(clause):
                steps.append({"action": "stop"})
                continue
            if any(k in clause for k in ("繼續", "恢復", "開始工作", "回去工作")):
                steps.append({"action": "resume"})
                continue

            # Clean / schedule / prioritize
            sweep = any(k in clause for k in ("掃", "吸"))
            mop = "拖" in clause
            general = any(k in clause for k in ("清理", "清潔", "打掃", "處理", "弄乾淨", "打翻", "灑", "潑"))
            urgent = any(k in clause for k in ("優先", "馬上", "立刻", "緊急", "插隊"))
            delay_s = _parse_delay_seconds(clause)

            if not (sweep or mop or general or urgent):
                continue
            mode = "sweep_then_mop" if general or (sweep and mop) else ("mop" if mop else "sweep")

            # Delayed / scheduled task
            if delay_s is not None:
                steps += [{"action": "schedule", "zone": z, "mode": mode, "delay_s": delay_s} for z in zones]
                continue

            # Urgent priority boost
            if urgent and not (sweep or mop):
                for z in zones:
                    st = {"action": "prioritize", "zone": z}
                    if general:
                        st["mode"] = "sweep_then_mop"
                    steps.append(st)
                continue

            # Ambiguous remote reference ("把那邊拖一下" without specifying any zone)
            if zones[0] is None and any(k in clause for k in ("那邊", "那裡", "某處")) and not any(k in clause for k in ("這裡", "這邊")):
                steps.append({
                    "action": "clarify",
                    "question": f"請問「那邊」是指哪一個區域呢？（例如：生鮮區、入口、收銀區）",
                    "pending_action": "clean_zone",
                    "mode": mode,
                })
                continue

            steps += [{"action": "clean_zone", "zone": z, "mode": mode} for z in zones]

        deduped = [s for i, s in enumerate(steps) if i == 0 or s != steps[i - 1]]
        who = "all" if any(k in text for k in ("全部", "大家", "所有", "全體", "每台")) else "self"
        return validate({"steps": deduped, "parallel": "同時" in text, "who": who}, extra_zones)


SYSTEM_PROMPT = """你是賣場清潔機器人中控台的任務規劃器。使用者是對其中一台機器人說話（heard_by，角色 heard_by_role），
把指令轉成 JSON，不要輸出其他文字。
格式：{"steps":[...],"parallel":false,"who":"self"}
who：指令是對這台機器人說的用 "self"；說「全部、大家、所有人、所有機器人」時用 "all"。
可用動作：
- {"action":"clean_zone","zone":<區域或 null>,"mode":"sweep"|"mop"|"sweep_then_mop"}
  乾的垃圾（紙屑、灰塵、碎片）用 sweep；液體（水、濕、灑出來）用 mop；
  液體混著固體（打翻飲料連同杯子或玻璃、黏黏的）或只說「清理、打掃、處理」時用 sweep_then_mop。
- {"action":"avoid","object":"cable"|"box"|"cart"|"pallet"}  之後都要避開這類物體（延長線也是 cable）
- {"action":"clear_obstacles","zone":<區域或 null>}  派機械手臂機器人把紙箱、推車、棧板搬到倉儲區（電線不能搬，只會繞開）
- {"action":"dock"}  回充電站待命（收工、沒電、回去休息）
- {"action":"stop"}  停下來，原地待命
- {"action":"resume"}  恢復工作
- {"action":"query_status","topic":"summary"|"dirt"|"energy"|"tasks"|"crowd","zone":<可選區域>}  查詢機隊電量水量、剩餘髒污、進度或人潮
- {"action":"cancel_task","zone":<可選區域>}  取消指定區域或目前的任務
- {"action":"prioritize","zone":<區域>,"mode":<可選>}  緊急優先處理某區
- {"action":"schedule","zone":<區域或 null>,"mode":"sweep"|"mop"|"sweep_then_mop","delay_s":<秒數>}  延後幾秒或幾分鐘再執行清潔
- {"action":"forbid_zone","zone":<區域>}  把某區設為臨時施工／安全禁區，所有機器人繞開
- {"action":"unforbid_zone","zone":<區域>}  解除該區的臨時禁區
- {"action":"clarify","question":"請問要...？","pending_action":"clean_zone"|"clear_obstacles","mode":<可選>}  僅當指令明顯缺區域且說「那邊」無法判斷時反問
區域只能用：%s。「收銀台」就是收銀區。
指令說「這邊、這裡」時 zone 一定用 null，系統會改用聽到指令那台機器人所在的區域，不要自己猜。
如果 context 裡有 pending_clarify 且使用者補充了區域名稱，直接補完原本的動作。
只輸出指令真正要求的動作，不要自己加 stop 或 avoid。steps 依指令的先後順序排列；只有使用者說「同時、一起」時 parallel 才是 true。"""

EXAMPLES = [
    ("這裡有人打翻飲料，處理一下", {"steps": [{"action": "clean_zone", "zone": None, "mode": "sweep_then_mop"}],
                                   "parallel": False, "who": "self"}),
    ("貨架A區地上有很多灰塵", {"steps": [{"action": "clean_zone", "zone": "貨架A區", "mode": "sweep"}],
                              "parallel": False, "who": "self"}),
    ("小心地上的電線，然後去拖入口", {"steps": [{"action": "avoid", "object": "cable"},
                                               {"action": "clean_zone", "zone": "入口", "mode": "mop"}],
                                     "parallel": False, "who": "self"}),
    ("所有機器人先停一下", {"steps": [{"action": "stop"}], "parallel": False, "who": "all"}),
    ("先清潔冷凍區，再把促銷區跟收銀區一起掃一掃",
     {"steps": [{"action": "clean_zone", "zone": "冷凍區", "mode": "sweep_then_mop"},
                {"action": "clean_zone", "zone": "促銷區", "mode": "sweep"},
                {"action": "clean_zone", "zone": "收銀區", "mode": "sweep"}], "parallel": True, "who": "self"}),
    ("現在哪裡還沒掃？順便回報一下電量",
     {"steps": [{"action": "query_status", "topic": "dirt"}, {"action": "query_status", "topic": "energy"}],
      "parallel": False, "who": "self"}),
    ("30秒後再去拖入口",
     {"steps": [{"action": "schedule", "zone": "入口", "mode": "mop", "delay_s": 30}],
      "parallel": False, "who": "self"}),
]


def plan_schema(known_zones=None):
    """JSON schema handed to Ollama's structured output, dynamically including any custom zones."""
    all_zones = list(dict.fromkeys([*ZONES, *(known_zones or ())]))
    return {
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": sorted(ACTIONS)},
                    "zone": {"type": ["string", "null"], "enum": [*all_zones, None]},
                    "mode": {"type": "string", "enum": sorted(MODES)},
                    "object": {"type": "string", "enum": sorted(OBSTACLE_KINDS)},
                    "topic": {"type": "string", "enum": sorted(QUERY_TOPICS)},
                    "delay_s": {"type": "integer"},
                    "question": {"type": "string"},
                    "pending_action": {"type": "string", "enum": ["clean_zone", "clear_obstacles", "forbid_zone"]},
                },
                "required": ["action"],
            }},
            "parallel": {"type": "boolean"},
            "who": {"type": "string", "enum": ["self", "all"]},
        },
        "required": ["steps", "parallel", "who"],
    }


class OllamaPlanner:
    """Any model served by a local Ollama (Gemma 3, Llama 3.x, Phi-4, Granite ...); the model name is config."""

    synchronous = False

    def __init__(self, model, url="http://localhost:11434", timeout=60):
        self.model, self.url, self.timeout = model, url.rstrip("/"), timeout
        self.name = f"ollama:{model}"
        self.fallback = RulePlanner()

    def plan(self, text, context=None):
        context = context or {}
        known_zones = list(dict.fromkeys([*ZONES, *(context.get("zones") or ())]))

        def ask(command, ctx=None):
            return {"role": "user", "content": json.dumps({"command": command, **(ctx or {})}, ensure_ascii=False)}

        messages = [{"role": "system", "content": SYSTEM_PROMPT % "、".join(known_zones)}]
        for command, answer in EXAMPLES:
            messages += [ask(command), {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]
        # Include recent dialog turns for multi-turn awareness
        for turn in (context.get("history") or [])[-4:]:
            role = "user" if turn["from"] == "user" else "assistant"
            messages.append({"role": role, "content": turn["text"]})
        slim_ctx = {k: v for k, v in context.items() if k not in ("history", "zones")}
        body = {
            "model": self.model,
            "stream": False,
            "format": plan_schema(known_zones),
            "keep_alive": "30m",  # stay loaded between commands so each reply takes ~1 s, not a reload
            "options": {"temperature": 0},
            "messages": messages + [ask(text, slim_ctx)],
        }
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                content = json.loads(resp.read())["message"]["content"]
            plan = validate(json.loads(content), known_zones)
            if plan["steps"]:
                return plan
            note = "LLM 回傳空計畫"
        except Exception as e:  # unreachable server, model missing, malformed JSON
            note = f"LLM 失敗（{type(e).__name__}）"
        plan = self.fallback.plan(text, context)
        plan["note"] = f"{note}，改用規則規劃器"
        return plan


def make_planner(cfg):
    if cfg.get("backend") == "ollama":
        return OllamaPlanner(cfg.get("model", "gemma3:4b"), cfg.get("url", "http://localhost:11434"),
                             cfg.get("timeout", 60))
    return RulePlanner()
