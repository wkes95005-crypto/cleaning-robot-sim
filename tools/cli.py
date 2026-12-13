#!/usr/bin/env python3
"""Interactive Terminal CLI for the Cleaning Robot Fleet AI Agent.

Connects to a running simulator dashboard (default http://127.0.0.1:8780), or runs
standalone in-process with `--local` for headless/SSH debugging.

Commands:
  /robot <ID>         Switch addressed robot (A1, M1, S1, S2)
  /models             List available local Ollama models + rule engine
  /model <name|idx>   Hot-switch LLM model without restarting
  /queue              Inspect active mission & FIFO command queue
  /clear              Clear pending FIFO command queue
  /abort              Abort active mission & clear queue
  /estop              0ms emergency stop entire fleet
  /teleop <auto|teleop>  Toggle selected robot control mode (w/a/s/d/e in teleop)
  /policy k=v ...     Live policy switch (e.g. /policy path=whca global_planner=dijkstra tandem_follow=true)
  /status             Show fleet energy, dirt, KPI & agent health
  /quit               Exit CLI
  <any text>          Send command (use ';' or '；' for multi-command FIFO batch)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class RemoteClient:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def get(self, path: str):
        with urllib.request.urlopen(f"{self.base}{path}", timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def post(self, path: str, body: dict):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(f"{self.base}{path}", data=data,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                return json.loads(exc.read().decode("utf-8"))
            except Exception:
                return {"ok": False, "error": f"HTTP {exc.code}"}


def _parse_val(v: str):
    low = v.lower()
    if low in ("true", "on", "1", "yes"):
        return True
    if low in ("false", "off", "0", "no"):
        return False
    try:
        return float(v) if "." in v else int(v)
    except ValueError:
        return v


def print_status(client: RemoteClient, rid: str):
    st = client.get("/api/state")
    h = client.get("/api/health")
    ag = st.get("agent") or {}
    kpi = st.get("kpi") or {}
    pol = st.get("policies") or {}
    print(f"\n[t={st['time_s']}s] 場地={st['map']['layout']} | 對象={rid} | 模型={ag.get('model')} ({ag.get('state')}) | 佇列={ag.get('queue_length', 0)}")
    print(f"  策略: path={pol.get('path')} global={pol.get('global_planner')} ctrl={pol.get('local_controller')} "
          f"patrol={pol.get('patrol')} dispatch={pol.get('dispatch')} tandem={pol.get('tandem_follow')} self_heal={pol.get('self_heal')}")
    print(f"  髒污: 場上 {st['stats']['dirt_left']}（已知 {st['stats']['dirt_known']}）| 已清 {st['stats']['cleaned']} | "
          f"MTTD={kpi.get('mttd_s')}s MTTR={kpi.get('mttr_s')}s AvgExp={kpi.get('avg_search_expanded')} SelfHeals={kpi.get('self_heals', 0)}")
    for r in st["robots"]:
        extra = f" 水箱={r['water']}%" if r["water"] is not None else (f" 集塵={r['dustbin']}%" if r["dustbin"] is not None else "")
        mode_tag = " [TELEOP]" if r.get("control_mode") == "teleop" else ""
        fol_tag = f" [跟隨 {r['follow_target']}]" if r.get("follow_target") else ""
        print(f"  - {r['id']} ({r['label']}){mode_tag}{fol_tag}: pos=({r['x']},{r['y']}) 電量={r['battery']}%{extra} 狀態={r['fault'] or r['state']}")
    print(f"  健康檢查: uptime={h.get('uptime_s')}s ollama_online={ag.get('llm_online')} asr={h.get('asr', {}).get('name')}\n")


def main():
    ap = argparse.ArgumentParser(description="Interactive CLI for Cleaning Robot Fleet AI Agent")
    ap.add_argument("--url", default="http://127.0.0.1:8780", help="Running dashboard server URL")
    ap.add_argument("--robot", default="S1", help="Default robot ID to address (A1/M1/S1/S2)")
    args = ap.parse_args()

    client = RemoteClient(args.url)
    rid = args.robot
    try:
        health = client.get("/api/health")
    except Exception as exc:
        print(f"無法連線至模擬器伺服器 {args.url}：{exc}\n請先執行 python3 run.py")
        sys.exit(1)

    ag = health.get("agent") or {}
    print("============================================================")
    print(f"賣場清潔機器人 AI 代理人終端機 CLI | 連線：{args.url}")
    print(f"目前對象：{rid} | 模型：{ag.get('model')} | 可用：{ag.get('available_models') or ['rule']}")
    print("輸入指令（可用 ； 一次排隊多筆），或輸入 /help 查看控制指令")
    print("============================================================")

    last_chat_len = len(client.get("/api/state").get("chat") or [])

    while True:
        try:
            line = input(f"[{rid}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n離開 CLI。")
            break
        if not line:
            continue

        if line in ("/q", "/quit", "/exit"):
            break
        if line in ("/h", "/help"):
            print(__doc__)
            continue
        if line == "/status":
            print_status(client, rid)
            continue
        if line.startswith("/robot "):
            rid = line.split(None, 1)[1].strip().upper()
            print(f"已切換對話與控制對象為：{rid}")
            continue
        if line == "/models":
            m = client.get("/api/agent/models?refresh=1")
            models = ["rule"] + list(m.get("available_models") or [])
            print(f"目前使用：{m.get('model')}（Ollama 在線={m.get('llm_online')}）")
            for idx, name in enumerate(models):
                mark = " *" if name == m.get("model") else ""
                print(f"  [{idx}] {name}{mark}")
            continue
        if line.startswith("/model "):
            target = line.split(None, 1)[1].strip()
            if target.isdigit():
                m = client.get("/api/agent/models")
                models = ["rule"] + list(m.get("available_models") or [])
                i = int(target)
                if 0 <= i < len(models):
                    target = models[i]
            res = client.post("/api/agent/model", {"model": target, "background": False})
            print(f"切換結果：{res}")
            continue
        if line == "/queue":
            st = client.get("/api/state").get("agent") or {}
            print(f"執行中：{st.get('active_command')} | 待執行 ({st.get('queue_length', 0)}):")
            for it in st.get("queue") or []:
                print(f"  - [{it['id']}] ({it['robot']}) {it['text']}")
            continue
        if line == "/clear":
            print(client.post("/api/agent/queue", {"action": "clear"}))
            continue
        if line == "/abort":
            print(client.post("/api/agent/queue", {"action": "abort"}))
            continue
        if line == "/estop":
            print(client.post("/api/teleop", {"action": "estop"}))
            continue
        if line.startswith("/teleop "):
            arg = line.split(None, 1)[1].strip().lower()
            if arg in ("auto", "teleop"):
                print(client.post("/api/teleop", {"action": "mode", "robot": rid, "mode": arg}))
            elif arg in ("w", "a", "s", "d", "e"):
                if arg == "e":
                    print(client.post("/api/teleop", {"action": "work", "robot": rid}))
                else:
                    delta = {"w": (0, -1), "s": (0, 1), "a": (-1, 0), "d": (1, 0)}[arg]
                    print(client.post("/api/teleop", {"action": "move", "robot": rid, "dx": delta[0], "dy": delta[1]}))
            else:
                print("用法：/teleop auto|teleop|w|a|s|d|e")
            continue
        if line.startswith("/policy "):
            body = {}
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    body[k.strip()] = _parse_val(v.strip())
            print(client.post("/api/policy", body))
            continue

        # Send natural-language command (single or batch)
        res = client.post("/api/command", {"robot": rid, "text": line})
        if not res.get("ok"):
            print(f"錯誤：{res}")
            continue
        # Wait briefly and display robot replies + reasoning trace
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            time.sleep(0.35)
            st = client.get("/api/state")
            chat = st.get("chat") or []
            ag_st = st.get("agent") or {}
            if len(chat) > last_chat_len:
                new_msgs = chat[last_chat_len:]
                last_chat_len = len(chat)
                for m in new_msgs:
                    if m["from"] == "robot" and not (m.get("meta") or {}).get("pending"):
                        meta = m.get("meta") or {}
                        tag = f"[{meta.get('model', '')} {meta.get('ms', '')}ms]" if meta.get("model") else ""
                        print(f"🤖 {m['robot']} {tag}: {m['text']}")
                        mid = meta.get("mission_id")
                        tr = (ag_st.get("traces") or {}).get(mid) if mid else None
                        if tr:
                            for ev in tr.get("events") or []:
                                if ev["type"] == "thought":
                                    print(f"   💭 思考: {ev.get('thought')}")
                                elif ev["type"] == "tool_call":
                                    print(f"   🔧 工具: {ev.get('action')}({json.dumps(ev.get('args', {}), ensure_ascii=False)})")
                if not ag_st.get("active_command") and ag_st.get("queue_length", 0) == 0:
                    break
            elif not ag_st.get("active_command") and ag_st.get("queue_length", 0) == 0:
                break


if __name__ == "__main__":
    main()
