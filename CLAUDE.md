# FrameWorkers — Claude 项目说明

> 本文件是给 AI（Claude）看的全局上下文。**项目内不再为子目录维护 README 作为 AI 上下文**——
> 模块说明就一行写在下方目录树里；要了解细节请直接 `Read` / `Grep` 源码（代码是事实，文档容易腐烂）。
> 真要写局部指令，请在子目录放 `CLAUDE.md` 而不是 README。
> 对外用户向的 README 仅保留：根 `README.md`、`interface/`。

## 一句话定位

任务编排 + 多模态 Agent 框架：Director 推理 + 编排 → Plan Stack 持久化 PlanStep → Assistant 执行 sub-agent 流水线 → Workspace 落盘。

> **唯一 Director：`director_agent/`**。一条 user message → Upfront planner 产出完整 pipeline 计划 → 一次 `POST /api/plan-stack/modify` 批量写入 Plan Stack → 按 execution pointer 顺序跑每个 PlanStep。
>
> **失败走 replan-or-halt，不是静态 DAG**：PlanStep 返回 FAILED 时，director 调 `planner.replan_on_failure(...)` → `ReplanDecision`。replanner 内部 3 次 LLM retry 吸收抖动（network / malformed JSON / empty sample，对齐 `aplan_pipeline_upfront`），最终两条路径：**replan**（`remove_steps_from_layers` 删光 PENDING tail + 追加新 layer 承载新 tail，pointer 自然走到新 layer 第 0 步）/ **halt**（replanner 给不出 actionable tail 或 `MAX_REPLAN_ROUNDS` 耗尽 → director 发 "Pipeline halted: …" 消息后 `return`，executor 不再静默推进 pointer，等用户下一条消息触发新 plan）。**没有 "retry" 路径**（PlanStep 不会从 FAILED 重置为 PENDING + pointer 回滚），**也没有 "skip" 路径**（不会静默跳过失败 step 继续跑残余 pending tail）—— 这两种行为在旧文档里出现过，已与代码同步删除。已 COMMIT 的 step（COMPLETED / CANCELLED / FAILED）永不被改写，committed history append-only。Plan Stack 的数据单元就是 `PlanStep` = 一次计划中的 agent execution；`AgentExecution.step_id` 外键回指。

## 顶层目录

```
FrameWorkers/
├── agents/                  # Sub-agent 流水线实现 + 注册表（运行时核心）
│   ├── __init__.py          # AGENT_REGISTRY；新 agent 必须在此登记 DESCRIPTOR
│   ├── base_agent.py        # LLMBaseAgent（异步 pipeline 执行体）
│   ├── base_evaluator.py    # 三层评估（结构/创意/资产）+ 重试预算
│   ├── descriptor.py        # SubAgentDescriptor（build_input / build_equipped_agent / run）
│   ├── agent_registry.py    # AgentRegistry 单例 + 从 AGENT_REGISTRY 注册聚合
│   ├── common_schema.py     # ArtifactCaption / ImageReferenceEntry / Meta / ImageAsset 等共享 Pydantic 类型
│   ├── story/               # 文本类 agent：agent / schema / evaluator / descriptor
│   ├── screenplay/          # 同上
│   ├── example_agent/       # 模板：照它新建 agent
│   ├── keyframe/            # 媒体类 agent，含 materializer.py
│   ├── video/               # 同上
│   ├── audio_mix/ music/ narration/ narrator/   # 音频类 agent（各自独立目录，无统一 audio/ 父目录）
│   ├── intake/              # raw upload → caption-rich artifact 的 intake agent：intake_image / intake_video / intake_audio（audio=speech/music/ambient 分类 + audible summary，Gemini 音频多模态；text 已退役走 workspace.persist_raw_upload）
├── plan-stack-backend/      # Flask 后端：Plan Stack + Assistant
│   ├── run.py               # 入口（默认 5002）
│   └── src/
│       ├── app.py           # Flask app factory
│       ├── common_http.py   # plan_stack + assistant 共用 HTTP 工具
│       ├── plan_stack/      # Plan Stack 分层管理：routes / state_store / execution_flow / batch_mutator / storage
│       └── assistant/       # descriptor 流水线执行 + workspace 落盘
│           ├── service.py   # AssistantService（核心执行入口）
│           ├── routes.py
│           └── workspace/   # 文件 / global_memory / 日志 / 资产索引
├── director_agent/          # 唯一 director：Upfront planner 生成完整 pipeline 计划 → 写入 Plan Stack → 推进 execution pointer
├── inference/               # LLM 客户端 + 多模态生成（独立库）
│   ├── clients/             # base/ + implementations/（default / gpt5 / custom_model）
│   ├── generation/          # image / video / audio 注册表与 Service；fal_helpers 共享 fal.ai 后端
│   └── MODELS.md            # 可用模型清单（保留，给人查）
├── interface/               # Vue 3 + Vite 前端（聊天 / 任务栈监控）
├── scripts/                 # 一次性脚本（如 run_storyboard_to_video.py）
├── _workspaces/             # Workspace 运行时落盘目录（不要手改）
├── install_requirements.py  # conda env=frameworkers，可重复执行
└── inference_runtime.yaml
```

## 关键工作流入口

- **启动后端**：`cd plan-stack-backend && python run.py`（端口 5002）
- **启动 director**：`cd director_agent && python run.py`
- **前端**：`cd interface && npm run dev`
- **storyboard → video 端到端脚本**：`scripts/run_storyboard_to_video.py`

## 核心约定（强约束，违反请提醒用户）

1. **Sub-agent 解耦**：每个 agent 自包含（schema / evaluator / descriptor / 可选 materializer），互不依赖。
2. **统一格式**：跨 agent 数据契约就是 `descriptor.build_input(step_id, resolved_artifacts)` 这一个函数签名 —— `resolved_artifacts` 由 `InputResolver` 输出，类型是 `dict[label_name, ResolvedArtifactEntry | list[ResolvedArtifactEntry]]`。`ResolvedArtifactEntry`（见 `agents/common_schema.py`）字段固定为 `{caption, scope, path, mime, payload?}`，`(single)` label 映射到一个 entry，`(collection)` label 映射到 entry 列表。要给 entry 加字段？只改 `common_schema.py` 的 `ResolvedArtifactEntry` 一处；要加一个 **新 channel**（新的 `build_input` 参数）才需要改 13 处 descriptor 签名——这种 cross-cutting 改动本来就应该在 PR review 里显眼。不要在 agent 内部自造对外结构。
3. **不在 assistant 层硬编码 agent 逻辑**：assistant 只负责调度与 workspace 落盘；任何 agent 特定的处理必须放在 agent 自己的 descriptor / materializer 里。
4. **新 agent 注册**：写完后必须在 `agents/__init__.py` 的 `AGENT_REGISTRY` 登记 `DESCRIPTOR`，否则不会被发现。
5. **HTTP 层**：`plan_stack`（URL 对外 `/api/plan-stack`）和 `assistant` 路由共用 `plan-stack-backend/src/common_http.py` + `api_serialize.serialize_for_api`，不要在 routes 里重复写校验/序列化。
6. **Workspace 单例**：所有 sub-agent 共享一个 workspace（`file_manager` / `global_memory` / `log_manager` / `artifact_writer` / `input_resolver`），不要绕开它直写磁盘。
7. **对内严控，对外宽进（Postel's Law at the agent layer）**：每个 agent 对**自己的** output schema 严格维护（Pydantic + evaluator），这些 schema 服务的是 agent 自己的评估、持久化、materialization。但是**读上游产物时零假设**：`build_input` 默认应把 `resolved_artifacts[label].payload` 作为 **JSON 文本**透传（`json.dumps(payload, ensure_ascii=False, indent=2)` 塞进 typed_input 的某个 `*_json_text: str` 字段），让 agent 自己的 LLM 从 prompt 里读这段文本、理解上游形状并生成自己的输出。**不要**在 `build_input` 或 agent 代码里写 `payload.get("content").get("scene_outline")` 这种字符串 key 访问 —— 它把上游 schema 的内部字段名硬编码进下游，造成 O(N×M) 的隐性耦合，而且上游漂移后只会静默降级为空 list 而不是报错。**跨 agent 的结构约定（例如 `prop_id = prop_NNN`、`keyframe_count == 1`、`shot_id = sh_NNN` 格式）是 producer 的义务，但是由 LLM 直接产出 + evaluator 捕获 drift + rework 修正**：在 producer 的 user-message template + `system_prompt` 里把格式明确要求出来，在 evaluator 的 `check_structure` 里加格式 / 序号 / count 的正则或相等检查，让 drift 触发 rework。**不要**在 `recompute_metrics` 里"悄悄修正" LLM 输出（那是 silent override，会让真实的 drift 被屏蔽），**也不要**在 consumer 侧做 defensive parse。`recompute_metrics` 只做**纯派生** —— 把 count / sum / 分类统计这种 LLM 从未被要求写（user-message template 里根本不展示的）字段填上。现成参考：`agents/screenplay/descriptor.py` 的 `build_input` + `agents/screenplay/agent.py` 的 `system_prompt` / `SCREENPLAY_OUTPUT_TEMPLATE` / `recompute_metrics` + `agents/screenplay/evaluator.py` 的 `check_structure`（Story → Screenplay 边是这条原则的落地范本）。

8. **Director prompt 构成：basic info ≠ scaffold**。Director 做 routing 看到的 prompt 必须按"信息类别"严格分层，任何 ablation / 训练数据构造之前都要先把每块归类清楚，不能笼统叫"bare"。

   **basic info（必须在 prompt 里，不可剥）：**
   - Task 定义 + 输出 JSON schema
   - 结构规则（framework invariants：每个 agent ≤1 次 / plan 非空 / flat order 等；text intake 已退役，chat/文本上传由 `workspace.persist_raw_upload` 直接落成 `[creative_brief]` 全局 artifact，plan 不再从 IntakeTextAgent 起步）
   - `allowed_ids`（**planner 可见**的 agent 名字列表 —— 注意「注册」与「planner 可见」是两个闸,现在**两个闸都按 `FW_CINE_CHAIN` 门控**:①**注册闸**:`agents/__init__.py::AGENT_REGISTRY` 默认 `FW_CINE_CHAIN=new` 只注册 **25 个**——classic 4（`_CLASSIC_CHAIN_DESCRIPTORS`={StoryAgent, ScreenplayAgent, KeyFrameAgent, VideoAgent})**根本不注册**,planner 和 `/api/assistant/execute` 都够不着;`FW_CINE_CHAIN=classic` 时才把这 4 个加回来 → 31 个（代码保留、env 可逆,不是物删,退役审计做完再 hard-delete。sub_agents 集成进 agents 后与 classic 链功能重叠,故 classic 默认退出注册）。**另:cine brain 里的 ComedyAgent 也已从注册表撤下**（代码已从本发行版移除）——7 个 cine brain 输出同一 StoryBrainOutput、共用同一 KeyframeSheet→ShotPrompt→Clip 下游、只有 system_prompt 不同,Comedy 只是"喜剧语气"这一味(NarrativeAgent 已覆盖)且从未被 execute,故退役;喜剧类 goal 现路由到 NarrativeAgent。所以 cine brain 现为 **6 个**（Narrative/Travelogue/Explainer/NewsBroadcast/Advertisement/Adaptation)。**再另:插图叙事 family 的 StorybookAgent（儿童 page-atomic 绘本 head）也已撤下注册**（代码已从本发行版移除）——儿童/低幼 register 不是结构差异,而是 IllustratedStoryAgent(agent_id `NarrationAgent`)从 brief 推断的**内容维度**(类比视觉媒介由 style_anchor 推断),两个近似 head 只会扰乱 LLM 路由,故合并成 IllustratedStoryAgent 单一插图叙事 head。**再另:StyleTransferAgent(视频风格迁移)也已撤下注册**（代码已从本发行版移除）——该功能不要了(题目+agents 双弃)且唯一后端 fal 已死,留着注册 = planner 可 route 到、一执行就 FAIL 的死 agent,故撤。**再另:AmbienceAgent 也已撤下注册**（2026-07-20,代码已从本发行版移除）——cine 链 Seedance `generate_audio` 原生自带环境音(再叠一轨=双层),且其唯一后端 fal stable-audio 已死,同 StyleTransfer 的"可路由必失败"病;illustrated 链的轻 foley 需求留待有后端(Lyria 氛围/自托管 AudioGen)再复活。②**可见闸**:`director_agent/router.py::_hidden_chain_ids()` 再从 catalog 滤——`new` 模式滤 classic（因已不注册,是冗余 no-op),`classic` 模式滤 cine 链（此时 31 全注册,靠这层把 cine 藏掉）。所以默认 planner 见 **25 个**;允许集以「当前 AGENT_REGISTRY − `_hidden_chain_ids()`」为准,不是固定数字）
   - **每个 agent 的完整 descriptor**（`AgentSpec` 的 `inputs / output_description / purpose_and_trigger` 三段，由 `render_catalog_entry()` 渲染成 ~1500 chars/agent × 20）—— 这**不是** scaffold，是告诉 planner "每个 agent 能干啥 / 吃啥 / 产啥" 的基本事实。跟"找人干活必须知道他能干啥"一个意思。

   **scaffold（ceiling-probing / ablation 用的拐杖，不是"加分项"——三者默认全 OFF，opt-in）：** 开了会**抬高路由准确率**(把答案的一部分提前喂给模型)，所以只用于探上限 / ablation，**绝不可当默认**(默认 = bare CORE,只给 basic info,让模型纯靠 descriptor 路由;这也保证与 core-prompt LoRA 的训练 prompt 一致)。`LlmSubAgentPlanner` 默认 `fewshots=False, policies=False`、`FW_TOPOLOGY` 默认 OFF。
   - **fewshots**：`_PLAN_UPFRONT_FEWSHOTS` 的 7 条 worked pattern 示例（"看例子"）。开关：`LlmSubAgentPlanner(fewshots=True)`（默认 False）。
   - **topology**：`topology.py::get_topology_block()` 注入到每个 catalog entry 尾部的 upstream/downstream hint 块（"看邻居"）。开关：`FW_TOPOLOGY=1`（默认 OFF）。
   - **routing policies**：`_PLAN_UPFRONT_CORE` 里"CREATIVE FLOW AUDIO / SUBTITLE INCLUSION / HIGHLIGHT TERMINAL / VIDEO_ANALYSIS INCLUSION" 4 条明示规则（"按规则条文"）。**当前硬编码在 core 里，应该抽成独立段 + 独立 flag**，与前两个同级。

   **命名规则：** 谈 ablation 时必须明确写"(fewshots=X, topology=Y, policies=Z)" 三元组。**禁止用"bare"一个词含糊指代**——之前 Gemini 61%（basic info 完整 + 无 fewshot + 无 topology + 有 policy）和 LoRA 训练数据（basic info 缺 descriptor + 无 fewshot + 无 topology + 有 policy）两个完全不同的 prompt 都被叫 "bare"，导致整个 ablation 对比错乱。

   **训练 LoRA 的准则：** LoRA 推理时的 prompt = LoRA 训练时的 prompt。两边都必须给 basic info（包含 descriptor），不给相当于让 LoRA 靠 SFT 统计规律硬背"agent 能干啥"，是次优设计。训练时想学什么 scaffold-free 行为就只在训练 prompt 里剥那几个 scaffold flag，basic info 保留。

## 核心数据流

```
用户消息 → Director Upfront planner 生成整条 PlanStep array
        → 一次 POST /api/plan-stack/modify 批量建 PlanStep + 挂进 Plan Stack
        → Director 按 execution pointer 顺序调 POST /api/assistant/execute {agent_id, step_id}
        → Assistant.execute_agent_for_step(agent_id, step_id)
        → build_execution_inputs（InputResolver 在 global_memory caption index 上语义召回 → resolved_artifacts dict）
        → descriptor.build_input(step_id, resolved_artifacts) → typed_input
        → LLMBaseAgent pipeline → evaluator → materializer（媒体类）
        → Workspace 落盘 → 回到 Director：FAILED 走 replan（retry / replan-tail / skip，见上文），否则 advance_execution_pointer

注意：execute HTTP body 只有 agent_id + step_id。任何用户原始输入（text/image/video/audio）必须**先**经
`POST /api/workspace/upload` + 跑对应 IntakeXxxAgent 落成 caption-rich workspace artifact，再由
InputResolver 通过 caption index 召回。
```

## 模型约束（强约束）

- **图片生成禁止用 flux**。**全线默认 Gemini @2K（2026-07-21 起默认）**：OpenAI gpt-image-2 账号 billing-dead,所有生图路径统一 `GeminiImageService` 直连 Google `gemini-3-pro-image-preview`（nano-banana-pro 线;CF AI Gateway native-Gemini Worker,`GEMINI_API_KEY` + `GEMINI_BASE_URL`;model 从 `INFERENCE_IMAGE_MODEL` 读,分辨率从 `FW_GEMINI_IMAGE_RESOLUTION`（=2K）读）。各路径：
  - **`agents/keyframe_sheet/` 等 (Director / cine pipeline)**：`select_image_service()` 默认 `gemini`（`.env` 亦显式 `FW_IMAGE_BACKEND=gemini`）；审-修环 `select_repair_image_service()` **跟随主渲染**（同后端修复防风格漂,不再单独钉死）。
  - **`agents/illustration/` 等插图路径**：`select_illustration_image_service()` 本就默认 Gemini（model 可由 `FW_ILLUSTRATION_IMAGE_MODEL` 覆盖）。
  - **`sub_agents/keyframe/`**：`FW_SUB_AGENTS_IMAGE_BACKEND` 默认 `nano_banana`（同一 Gemini 线,`FW_SUB_AGENTS_NANO_MODEL/RESOLUTION`）。anchor 是 t2i 1536×1024 **3-view 单图**，方向标签固定通用（character `FRONT/SIDE/BACK`,location `FRONT/BACK/OVERHEAD`）,PIL overlay,下游 i2i 显式指段;storyboard 是 multi-image i2i edit（grid 映射在 `_SHOT_PLAN_SYSTEM`）。
  - **历史结论留档（billing 复活后先重跑 A/B 再考虑切回）**：saiweng 水墨 A/B 曾实证 gpt-image-2 写意更厚 + 跨格 identity-lock 更稳;sub_agents 曾偏 OpenAI 还因 **Gemini 安全层会硬拦暗黑/暴力分镜**——暗黑剧情在现默认下可能吃 refusal,是已知代价。`FW_IMAGE_BACKEND=openai` / `FW_SUB_AGENTS_IMAGE_BACKEND=gpt_image_2` 保留为逃生门。**`FalImageService` 已删除**（fal 退役）。
- **视频生成有两条独立的 backend 选择路径**：
  - `sub_agents/pipeline.py` (sub_agents 实验流水线) — **默认 `volcano` = Seedance 2.0 走 ByteDance 官方 Volcano ARK 直连**（model `doubao-seedance-2-0-260128`，env `ARK_API_KEY` / `ARK_BASE_URL` / `ARK_VIDEO_MODEL`；接口在 `inference/generation/video_generators/service.py::ArkVideoService` 的 submit→poll→download，pipeline 入口 `_call_video_volcano`）。由 `FW_SUB_AGENTS_VIDEO_BACKEND` env 切换：`volcano` (默认) / `happyhorse` (`$0.14/s 720p`，便宜但 beat-following 弱，会跳过 transitional beats) / `veo`。**旧的 `seedance` (fal `bytedance/seedance-2.0/reference-to-video`) backend 已移除** —— 跟 volcano 同一个 Seedance 2.0 模型、只是走 fal 转售，纯冗余（设成这个值现在直接 `RuntimeError`）。`[Image N]` → `@图片N` 翻译（官方 Seedance 提示词指南的原生多图引用语法；fal 旧路径的 `@ImageN` 已随 seedance backend 一起移除）。ARK 按 **output token 计费**（poll 响应里的 `completion_tokens`），不是 fal 的 $/s，具体价格查 ARK 控制台。`generate_audio=True` 是**强约束**（Seedance **原生 foley** + 口型同步对白是刚需，**禁止**为躲字幕关掉它）；ARK audio 同样一锅炖 = SFX + ambient + lip-synced speech，无独立 disable-subtitle flag。**字幕（高频痛点）**：官方明确"**无法 100% 避免、无 API 参数可关**"，只能降概率 —— ① prompt 末尾注入官方中文负向"保持无字幕，避免生成任何文字或字幕"（已落地 `_call_video_volcano`）② 参考图里非必要文字先去掉（注意 storyboard sheet 自带白色 panel 序号 = 输入含文字，可能加剧，待权衡）③ 优先横屏（竖屏出字幕概率明显更高；已是 16:9）。pipeline 末尾另有 `subtitle_agent`（Whisper 受控烧字幕），所以更需要 Seedance 出无字幕片以免双重字幕。实证（sh_003 A/B）：Seedance 对 storyboard sheet 的 per-panel 时序跟随明显优于 HappyHorse；HappyHorse 会丢掉非 iconic 的 transitional beat（如 sh_003 beat 4 "cleaved beast"）。实现见 `sub_agents/pipeline.py::_call_video_volcano` + `inference/generation/video_generators/service.py::ArkVideoService`。
  - `inference/generation/video_generators/service.py` (`agents/` Director pipeline) — **默认 ARK/Seedance 2.0**（`ArkVideoService`，与 sub_agents 同一个 Volcano ARK 后端：`[Image N]→@图片N` 多图引用 + 原生 foley + 480p），Hunyuan / Wavespeed 备用。由 `FW_VIDEO_BACKEND` env 切换：
  - `FW_VIDEO_BACKEND=ark`（**代码默认**；`seedance` / `volcano` 同义）→ `ArkVideoService`，model 从 `.env::ARK_VIDEO_MODEL` 读（当前 `doubao-seedance-2-0-260128`）。cine 的 ClipAgent 与经典 VideoAgent 现在都默认走它。
  - `FW_VIDEO_BACKEND=hunyuan` → `HunyuanVideoService`，POST 到 `http://<node>:<port>/i2v`，端点 URL 来自 `HUNYUAN_VIDEO_ENDPOINT_URL`。仅评测 baseline 场景显式设这个值；production 不走这条。注意 Hunyuan I2V 训练分布 cap 在 ≈5s（129 frames @ 24fps），10s/15s 不支持——只对它做对比时才会触到这个限制。
  - `FW_VIDEO_BACKEND=wavespeed` → `WavespeedVideoService` 备用通路。
  实现见 `inference/generation/video_generators/service.py`，由 `select_video_service()` 在 `FW_USE_REAL_MEDIA_GEN=1` 时根据 `FW_VIDEO_BACKEND` 选中（默认 ark）。**`FalVideoService`（fal/Kling）已删除**（fal 退役）；它承载的 Kling 风格提示词合成 `_compose_prompt` 已抽成模块级 `_compose_video_prompt`，由 ARK / Hunyuan / Wavespeed 复用。
- **其余媒体后端 + fal 当前范围**：TTS→`GeminiTTSService`、STT→**默认 `GeminiTranscriptionService`（段级时间戳,Gemini 音频多模态,`select_transcription_service` 默认;OpenAI Whisper 两个账号都没额度/401、fal 已删,故切 Gemini）**;`FW_STT_BACKEND=openai` opt-in 回 `OpenAITranscriptionService`（word-level 时间戳,最精,需 OpenAI billing）、upscale→`SeedVRSelfHostUpscaleService`。**fal 已全局退役**（余额耗尽）——凡有 Gemini / OpenAI / ARK / SeedVR 替代的（image / video / tts / stt / upscale）全部切走，对应的 `Fal{Image,Video,Transcription,Upscale}Service` 类已删除。**fal 残余**：music 的 legacy fallback（`select_audio_service`：`LYRIA_KEY` 未设时 → `FalAudioService`，账号已耗尽实际不可用）。music 的真替代已接：**`LYRIA_KEY`（真 Google API key,非 CF 网关 token）设了就走 `GeminiLyriaMusicService`**（Google Lyria RealTime,Live API WebSocket 直连;CF 网关不转 WS、cfut token 过不了 Google 鉴权,已实测）。**AmbienceAgent 已退役撤注册**（2026-07-20:cine 链 Seedance 原生音频自带环境音,再叠一轨=双层;insert 链的轻 foley 需求留待有后端再复活;代码已从本发行版移除）。style-transfer 也已退役（`StyleTransferAgent` 撤注册）。`fal_helpers` 仅因 music fallback 保留。详见 `inference/MODELS.md`。
- API 表和前端页面里关于模型的描述必须跟 `.env` + 代码实际使用的一致，不要写错。

## 给 AI 的工作提示

- 改代码前先 `Read` 目标文件 + 同目录测试，不要凭直觉。
- 新增能力时优先复用 `inference/` 已有 client / generator，不要自己起 HTTP 调用。
- 写新 agent 照抄 `agents/example_agent/` 结构。
- 不要为新模块写 README；要写"给 AI 看的局部说明"就放 `CLAUDE.md`。
- **讨论设计 / 重构问题时不要偏袒现有代码**。用户质疑一个写法时，先**诚实**评估他的质疑是否成立（通常成立），而不是反射性地为现状辩护。现有代码只是上一次决策的产物，不是真理；"现在就是这么写的"不构成"应该继续这么写"的理由。同样适用于现有文档 / 注释 / CLAUDE.md 自己 —— 如果发现 stale，就地修，不要装没看见。
- **优先用有效的根因解法，不要堆补丁**。遇到问题先问"最简单、最有效的解法是什么"，而不是在一个有缺陷的机制上不断叠加指令 / 兜底 / monkeypatch 去掩盖症状。补丁让症状暂时消失，但机制还是错的，下一个补丁迟早再来。例（本仓库）：与其给 Seedance 喂一张网格图 + 用提示词求它"把第 N 格当时序"（模型根本不这么解析）+ 再用负向词压住烧进去的编号——根因解法是 **per-panel = per-call**（一格一次调用，时序天然确定）。验证同理：能真跑就真跑，不要用一串 monkeypatch 拼"近似验证"。
