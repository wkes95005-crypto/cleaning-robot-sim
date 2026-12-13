# 實作與變更紀錄（CHANGELOG）

## 2026-12-13 — 借鏡 `end_of_term` 全面升級：閉環 AI 代理人、多模型熱切換、安全快道、手動防呆與多演算法對照

本次更新全面吸收 `end_of_term` 專案之核心架構亮點，並在維持 2D 核心模擬純 Python 標準函式庫零依賴的前提下，完成四大面向 100% 整合實作與驗證：

### 一、新增與升級功能明細

#### 1. 自建閉環 AI 代理人、本機多模型熱切換、安全快道與 FIFO 佇列（`sim/agent.py`、`sim/console.py`）
- **零依賴 `LocalLLMClient` 與免重啟熱切換**：支援 **Ollama**（`/api/tags` 自動探索、GBNF JSON Schema `maxItems: 5`、`repeat_penalty: 1.15`、`keep_alive: 0` 即時卸載舊模型釋放記憶體、KV-Cache 預熱）與 **OpenAI-compatible** 端點，可在儀表板一鍵即時熱切換 `gemma3:4b` ↔ `llama3.2:3b` ↔ `rule`，且**切換模型時自動暫停並保留未完成任務於 FIFO 佇列首位，切換完成自動以新模型續跑**。
- **Plan → Execute → Observe → Re-Plan 感測閘控閉環**：新增 4 個唯讀感測工具（`inspect_world`、`find_dirtiest_zone`、`find_nearest_dirty_zone`、`find_best_robot`）與 11 個機隊派工／策略控制工具；呼叫空間感測工具時強制中斷同輪猜測性派工，待模型讀取真實觀測結果再重規劃；執行工具失敗時自動進入閉環重規劃並具備防重複護欄。
- **系統級異常閉環自癒（`self_heal`）**：目標受阻（`_on_skipped`）時自動偵測鄰近可移動障礙並派發高優先級 `A1` 搬移任務；`reactive` 避碰於短時間內連續發生讓行衝突時自動升級為 `WHCA*` 時空協同；低電量回充時自動解除鎖定並將任務交接給健康同型機器人。
- **`<10ms` 緊急安全快速通道 & FIFO 多指令佇列**：獨立攔截「急停／緊急停止／立刻停／全部停下／E-STOP」繞過 LLM 0ms 煞停並清空佇列；支援換行與分號（`；`）批次排隊依序執行、單筆刪除、每筆完畢自動清上下文（保留多輪澄清追問），並於對話窗內嵌**可折疊 AI 推理時間軸**（`思考 → 工具呼叫 → 觀測 → 閉環自癒`）與模型／延遲／Token 標籤。

#### 2. 單機手動接管（`TELEOP`）與防呆互鎖（`sim/robots.py`、`sim/engine.py`、`sim/server.py`）
- 支援針對任一機器人（`A1`／`M1`／`S1`／`S2`）即時切換 **`AUTO` 自動** ↔ **`TELEOP` 手動接管**，提供瀏覽器 `WASD`／方向鍵與網頁 3×3 虛擬方向鍵盤（含 `E` 手動清潔／手臂夾取放下）。
- **防呆互鎖與人工搶佔護欄**：`AUTO` 模式下前後端同步阻擋手動移動（HTTP `409` ＋ D-pad 禁用），唯有 `Space`／`🛑 急停` 永遠有效；切入 `TELEOP` 時立即將原任務安全釋放回任務黑板並清空該機佇列。

#### 3. 多演算法即時對照、掃拖編隊跟隨、交會視覺化與 Webots 物理控制器升級
- **全域路徑規劃即時切換（`sim/pathfinding.py`）**：支援 **`A*` / `Dijkstra` / `Weighted A*`** 即時切換與搜尋展開格數追蹤（KPI 顯示平均展開數、畫布可疊加紫色搜尋展開格）。
- **掃拖編隊跟隨模式（`tandem_follow`）**：開啟後閒置拖地機 `M1` 自動保持 2–3 格距離跟隨活躍掃地機即時接力拖地，畫布繪製青色跟隨連線。
- **交會禮讓動態視覺化**：機器人禮讓同儕或顧客時，畫布顯示黃色呼吸警示光圈與標籤（`讓行 A1`／`禮讓顧客`）。
- **Webots 物理模式區域控制器（`camera_feed.py`、`fleet_bridge.py`）**：新增 **`Regulated Pure Pursuit` ↔ `DWB 動態避障`** 即時切換、3D 光達靠右交會避讓與 `TELEOP` 真實差速輪直接駕駛。

#### 4. 語音硬體體驗、Click-to-Go、健康檢查與終端機 CLI
- **Web 儀表板語音升級（`web/index.html`、`web/app.js`、`web/style.css`）**：新增麥克風輸入裝置下拉選單＋「🔄 偵測麥克風」、Web Audio 即時收音音量條、快捷鍵 `Alt+V`、「辨識完自動送出」開關與即時辨識預覽；新增 `🎯 點擊前往 (Click-to-Go)` 地圖工具。
- **伺服器與開發工具（`sim/server.py`、`tools/cli.py`、`tools/benchmark.py`）**：新增 `/api/health`、`/api/agent/models`、`/api/agent/model`、`/api/agent/queue`、`/api/teleop`、`/api/goto`；伺服器啟動自動偵測埠號衝突並遞補（`8780~8790`／Webots `8781~8791`）；新增終端機互動 CLI `tools/cli.py`；`README.md` 補齊 Ubuntu/Linux Ollama 安裝與多模型下載教學。

### 二、驗證紀錄（2026-12-13）

1. **完整單元與整合測試**（`python3 -m unittest discover -s tests -t . -v`）：
   - 原有 48 項（`test_sim.py` + `test_extended.py`）＋ 新增 13 項（`tests/test_agent_and_upgrade.py`）= **61 / 61 全部通過（OK）**。
2. **語法與無頭模擬驗證**：
   - 全部 Python 模組通過 `py_compile`，`web/app.js` 通過完整 JS 語法檢查；`python3 run.py --headless 300` 碰撞數為 `0`（行人碰撞 `0`）。
3. **6 策略 Benchmark 實測**（`python3 tools/benchmark.py --seeds 2 --ticks 500 --people`）：

| Policy | MTTD (s) | MTTR (s) | Cleaned | Left | Dist (m) | 能效 | 平均展開格 (AvgExp) | Yield | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (`A*`) | 32.0 | 49.5 | 26.5 | 8.0 | 800.2 | 0.12 | 83.0 | 19.0 | 0.0 |
| `dijkstra_base` (`Dijkstra`) | 34.9 | 53.8 | 30.5 | 5.5 | 785.0 | 0.15 | **293.7** | 20.5 | 0.0 |
| `adaptive_patrol` | 33.1 | 44.8 | 28.0 | 13.0 | 735.8 | 0.15 | 78.4 | 46.0 | 0.0 |
| `smart_dispatch` | 32.2 | 44.5 | 28.0 | 14.5 | 736.8 | 0.15 | 77.2 | 43.5 | 0.0 |
| `full_whca` | 32.6 | 52.1 | **33.0** | 7.0 | **697.2** | **0.18** | 93.2 | **12.5** | 0.0 |
| **`tandem_whca`** | **28.8** | **45.2** | 29.0 | 10.0 | 759.5 | 0.15 | **70.6** | 14.5 | **0.0** |

---

## 2026-12-07 — 全方位功能擴充與驗證

本次更新針對賣場清潔機器人調度模擬器完成了五大方向的完整擴充（2D 核心模擬維持純 Python 標準函式庫零依賴），涵蓋多機演算法、動態環境與物理、全視覺多類感知與定位、進階 LLM 多輪互動、以及儀表板分析／回放／基準評測工具。

---

### 一、新增與升級功能明細

#### 1. 全視覺多類偵測、2D 定位濾波與 Webots 物理驅動
- **7 類全視覺 YOLO 管線（髒污 + 障礙物／電線）**：
  - `webots/layout.py`、`webots/controllers/dataset_maker/dataset_maker.py` 支援同步散佈並以 Recognition Segmentation 自動產生 7 類標註（`dry`, `wet`, `mixed`, `box`, `cart`, `pallet`, `cable`），並新增 3D 顧客節點 `person_node`。
  - `sim/perception.py` 的 `yolo_detections()` 支援同時投影髒污（取框中心）與高障礙物（取框底邊中心）至地圖格；`SimDetector` 同步新增 2D 模擬視覺障礙偵測 `detect_obstacles()`。
  - `webots/yolo_worker.py` 與 `webots/train_yolo.py` 自動偵測 `cuda / mps / cpu`，並在 `.det.json` 輸出 `classes` 清單，讓 `fleet_bridge.py` 自動啟用端對端視覺障礙回報。
- **2D 定位濾波（MCL / 掃描匹配）與 Webots 真實差速驅動**：
  - 新增 `sim/localization.py`：純 Python 2D 粒子濾波（`ParticleFilterLocalizer`）與局部相關掃描匹配（`scan_match_2d`）。
  - 更新 `webots/protos/CleaningRobot.proto`（加入左右輪編碼器 `PositionSensor`、`cmd receiver` channel 8、機械手臂舉升關節）與 `webots/make_world.py`（加入 `cmd emitter` channel 8 並重新產生三份 `.wbt` 場景）。
  - 更新 `webots/controllers/camera_feed/camera_feed.py` 與 `webots/controllers/fleet_bridge/fleet_bridge.py`：支援 `CLEANSIM_DRIVE_MODE=physics` 真實差速輪馬達控制、含雜訊輪速里程計＋2D 掃描匹配定位、3D 顧客鏡像與回放錄製。

#### 2. 動態顧客模擬、多場地佈局與清潔物理細節
- **動態顧客／店員模擬（`sim/people.py`）**：
  - `CrowdManager` 模擬顧客由入口進入、A* 巡逛各區貨架、在收銀區排隊後離場，停留時有機率留下髒污；機器人保持社交安全距離並禮讓行人，中控台會依區域人潮密度延後擁擠區的例行清潔。
- **清潔物理深化（`sim/world.py`、`sim/events.py`、`sim/robots.py`）**：
  - 掃地機新增 **集塵盒容量**（`dustbin`，達 90% 自動召回充電站傾倒並交接原任務）。
  - 拖地機清潔後建立 **濕滑乾燥冷卻期**（`wet_floor`），乾燥期間其他機器人與顧客優先繞行。
  - 未清理液體隨時間緩慢 **擴散**（`liquid_spread`），顧客或掃地機踩過未清液體會帶出 **濕腳印二次污染**（`track_contamination`）。
- **多場地切換與線上地圖編輯（`sim/world.py`、`sim/mapping.py`）**：
  - `OccupancyMap` 與 `World` 解除固定尺寸限制，內建 3 套場地：`supermarket`（24m × 16m 標準賣場）、`convenience`（18m × 12m 便利超商）、`warehouse`（24m × 16m 窄走道倉儲），並支援畫牆／拆牆與另存 JSON 場地。

#### 3. WHCA* 時空協同避碰、智慧派工、熱區巡邏與故障容錯
- **時空預約多機路徑規劃（`sim/pathfinding.py`）**：實作 `ReservationTable` 與 `coop_astar`（Windowed Hierarchical Cooperative A*），防止窄走道對向死鎖與單步交換碰撞。
- **智慧派工成本與 UCB 熱區自適應巡邏（`sim/console.py`）**：
  - 派工改用快取 BFS 實際路程＋防滑緊急度（入口／收銀／生鮮液體優先）＋返航能源可行性評估。
  - 記錄歷史髒污熱力圖，巡邏採用 UCB1＋經驗髒污率＋未巡時長動態加權高頻熱區。
- **故障注入、心跳看門狗與通訊退化（`sim/bus.py`、`sim/console.py`、`sim/engine.py`）**：
  - `Bus` 支援模擬隨機掉包率、延遲抖動與弱訊區（高優先操作指令維持可靠傳遞）。
  - 支援對任意機器人注入 `stuck / offline / sensor / battery_drain` 故障，中控台透過心跳看門狗（`HEARTBEAT_TIMEOUT`）偵測斷線並立即釋放任務交由健康機器人接手。

#### 4. LLM 進階指令、多輪對話、自訂區域／禁區與語音播報
- **擴充動作與多輪澄清（`sim/planner.py`、`sim/console.py`）**：
  - 新增 `query_status`（查詢髒污／電量水箱集塵盒／任務／人潮／總結）、`cancel_task`、`prioritize`、`schedule`（延後預約排程，如「30秒後去拖入口」）、`forbid_zone`／`unforbid_zone`（施工禁區）、`clarify`（模糊指令反問並保留多輪上下文，下一輪回覆區域名稱自動接續執行）。
  - 支援任意新區域名稱（`label_zone(..., custom=True)`），動態注入 Ollama JSON Schema 並即時同步至本機 ASR `/prompt`。
- **跨平台本機 ASR（`tools/asr_server.py`）**：依序自動偵測 `mlx-whisper`（macOS Apple Silicon）→ `faster-whisper`（Linux/Windows CUDA/CPU）→ `openai-whisper`，並新增 `POST /prompt` 端點。

#### 5. 儀表板分析、時間軸回放與量化評測基準
- **錄製回放與匯出（`sim/recorder.py`、`sim/server.py`）**：自動定頻錄製精簡關鍵幀，提供 `/api/replay/frame`、`/api/replay/export`、`/api/replay/import` 與 `/api/export/csv`（含 KPI 報表）。
- **Web 儀表板升級（`web/index.html`、`web/style.css`、`web/app.js`）**：
  - 新增場地切換／另存、畫牆拆牆編輯器、框選自訂區域與臨時禁區、顧客模擬開關、各機器人獨立音色瀏覽器 **TTS 語音播報**。
  - 新增髒污熱力圖疊層、濕滑乾燥視覺化、顧客渲染、策略與掉包率即時切換、單機故障注入選單、集塵盒電量條、即時 KPI 與遙測折線圖、以及時間軸回放滑桿。
- **自動化策略基準工具（`tools/benchmark.py`、`tools/eval_planner.py`）**：批量多隨機種子對比 `baseline / adaptive_patrol / smart_dispatch / full_whca` 的 MTTD、MTTR、清除數、里程、稼動率、電量能效、讓行與碰撞次數。

---

### 二、檔案變更總覽

- **新增檔案**：
  - `sim/people.py` — 動態顧客與店員模擬、社交安全距離、人潮統計與二次污染
  - `sim/localization.py` — 2D 粒子濾波（MCL）與局部掃描匹配（`scan_match_2d`）
  - `sim/recorder.py` — 時間軸回放錄製器與 CSV/JSON 報表匯出
  - `tools/benchmark.py` — 多策略、多隨機種子無頭基準評測工具
  - `tests/test_extended.py` — 17 項涵蓋全部擴充功能的單元與整合測試
  - `CHANGELOG.md` — 本次實作與驗證紀錄
- **更新檔案**：
  - 核心模擬：`sim/world.py`、`sim/mapping.py`、`sim/pathfinding.py`、`sim/bus.py`、`sim/perception.py`、`sim/planner.py`、`sim/robots.py`、`sim/console.py`、`sim/engine.py`、`sim/server.py`、`sim/events.py`、`run.py`
  - 前端介面：`web/index.html`、`web/style.css`、`web/app.js`
  - Webots 3D 與 AI 工具：`webots/layout.py`、`webots/make_world.py`、`webots/protos/CleaningRobot.proto`、`webots/controllers/dataset_maker/dataset_maker.py`、`webots/controllers/camera_feed/camera_feed.py`、`webots/controllers/fleet_bridge/fleet_bridge.py`、`webots/yolo_worker.py`、`webots/train_yolo.py`、`webots/worlds/*.wbt`、`tools/asr_server.py`、`tools/eval_planner.py`
  - 設定與文件：`config.toml`、`README.md`

---

### 三、驗證紀錄

1. **單元與整合測試**（`python3 -m unittest discover -s tests -t .`）：
   - 原有 31 項（`tests/test_sim.py`）＋ 新增 17 項（`tests/test_extended.py`）= **48 / 48 全部通過（OK）**。
2. **HTTP 伺服器與儀表板端對端 API 驗證**：
   - 驗證靜態資源（`/`、`/app.js`、`/style.css`）與所有 API（`/api/map`、`/api/state`、`/api/command` 多輪對話／查詢／排程／禁區、`/api/zone` 自訂區域、`/api/nogo`、`/api/fault`、`/api/spawn` 顧客與牆面編輯、`/api/policy`、`/api/replay/frame`、`/api/replay/export`、`/api/export/csv`、`/api/layout` 三場地切換）皆回傳 200 OK 且狀態正確。
3. **無頭模擬與語法檢查**：
   - `python3 run.py --headless 300`：開啟顧客模擬、隨機事件與全部物理機制下 **0 次機器人碰撞、0 次行人碰撞**。
   - 全部 `.py` 檔案通過 `py_compile` 編譯檢查，`web/app.js` 通過完整語法檢查。
   - `python3 tools/eval_planner.py --extended --rule-only`：6 項新增互動指令全數通過。
4. **多策略 Benchmark 實測**（`python3 tools/benchmark.py --seeds 2 --ticks 600 --people`）：

| Policy | MTTD (s) | MTTR (s) | Cleaned | Left | Dist (m) | 能效 (格/%電) | Yield | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 31.0 | 49.1 | 35.0 | 9.0 | 955.0 | 0.14 | 19.0 | 0.0 |
| `adaptive_patrol` | 28.4 | 46.4 | 36.5 | 14.0 | 889.0 | 0.16 | 50.5 | 0.0 |
| `smart_dispatch` | 32.9 | 41.6 | 37.5 | 12.5 | 893.0 | 0.16 | 52.0 | 0.0 |
| **`full_whca`** | **29.9** | 51.2 | **39.0** | **7.5** | **871.8** | **0.17** | **12.5** | **0.0** |

另亦於 `convenience` 與 `warehouse` 場地各執行 `benchmark.py` 驗證，皆順利完成且碰撞數為 `0.0`。
