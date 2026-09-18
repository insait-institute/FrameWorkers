# FrameWorkers — Claude 项目说明

> 本文件是给 AI（Claude）看的全局上下文。**项目内不再为子目录维护 README 作为 AI 上下文**——
> 模块说明就一行写在下方目录树里；要了解细节请直接 `Read` / `Grep` 源码（代码是事实，文档容易腐烂）。
> 真要写局部指令，请在子目录放 `CLAUDE.md` 而不是 README。
> 对外用户向的 README 只有一个：根 `README.md`。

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
│   ├── audio_mix/ voiceover/ tts/   # 音频类 agent（各自独立目录，无统一 audio/ 父目录）
│   ├── music/               # 代码保留但**未注册**（后端无可用 key，见下文）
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
│   ├── clients/             # base/ + implementations/（只有 default_client.py）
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
2. **统一格式**：跨 agent 数据契约就是 `descriptor.build_input(step_id, resolved_artifacts)` 这一个函数签名 —— `resolved_artifacts` 由 `InputResolver` 输出，类型是 `dict[label_name, ResolvedArtifactEntry | list[ResolvedArtifactEntry]]`。`ResolvedArtifactEntry`（见 `agents/common_schema.py`）字段固定为 `{caption, scope, path, mime, payload?}`，`(single)` label 映射到一个 entry，`(collection)` label 映射到 entry 列表。要给 entry 加字段？只改 `common_schema.py` 的 `ResolvedArtifactEntry` 一处；要加一个 **新 channel**（新的 `build_input` 参数）才需要改 26 处 descriptor 签名——这种 cross-cutting 改动本来就应该在 PR review 里显眼。不要在 agent 内部自造对外结构。
3. **不在 assistant 层硬编码 agent 逻辑**：assistant 只负责调度与 workspace 落盘；任何 agent 特定的处理必须放在 agent 自己的 descriptor / materializer 里。
4. **新 agent 注册**：写完后必须在 `agents/__init__.py` 的 `AGENT_REGISTRY` 登记 `DESCRIPTOR`，否则不会被发现。
5. **HTTP 层**：`plan_stack`（URL 对外 `/api/plan-stack`）和 `assistant` 路由共用 `plan-stack-backend/src/common_http.py` + `api_serialize.serialize_for_api`，不要在 routes 里重复写校验/序列化。
6. **Workspace 单例**：所有 sub-agent 共享一个 workspace（`file_manager` / `global_memory` / `log_manager` / `artifact_writer` / `input_resolver`），不要绕开它直写磁盘。
7. **对内严控，对外宽进（Postel's Law at the agent layer）**：每个 agent 对**自己的** output schema 严格维护（Pydantic + evaluator），这些 schema 服务的是 agent 自己的评估、持久化、materialization。但是**读上游产物时零假设**：`build_input` 默认应把 `resolved_artifacts[label].payload` 作为 **JSON 文本**透传（`json.dumps(payload, ensure_ascii=False, indent=2)` 塞进 typed_input 的某个 `*_json_text: str` 字段），让 agent 自己的 LLM 从 prompt 里读这段文本、理解上游形状并生成自己的输出。**不要**在 `build_input` 或 agent 代码里写 `payload.get("content").get("scene_outline")` 这种字符串 key 访问 —— 它把上游 schema 的内部字段名硬编码进下游，造成 O(N×M) 的隐性耦合，而且上游漂移后只会静默降级为空 list 而不是报错。**跨 agent 的结构约定（例如 `prop_id = prop_NNN`、`keyframe_count == 1`、`shot_id = sh_NNN` 格式）是 producer 的义务，但是由 LLM 直接产出 + evaluator 捕获 drift + rework 修正**：在 producer 的 user-message template + `system_prompt` 里把格式明确要求出来，在 evaluator 的 `check_structure` 里加格式 / 序号 / count 的正则或相等检查，让 drift 触发 rework。**不要**在 `recompute_metrics` 里"悄悄修正" LLM 输出（那是 silent override，会让真实的 drift 被屏蔽），**也不要**在 consumer 侧做 defensive parse。`recompute_metrics` 只做**纯派生** —— 把 count / sum / 分类统计这种 LLM 从未被要求写（user-message template 里根本不展示的）字段填上。现成参考：`agents/screenplay/descriptor.py` 的 `build_input` + `agents/screenplay/agent.py` 的 `system_prompt` / `SCREENPLAY_OUTPUT_TEMPLATE` / `recompute_metrics` + `agents/screenplay/evaluator.py` 的 `check_structure`（Story → Screenplay 边是这条原则的落地范本）。

8. **Director prompt 构成：basic info ≠ scaffold**。Director 做 routing 看到的 prompt 必须按"信息类别"严格分层，任何 ablation / 训练数据构造之前都要先把每块归类清楚，不能笼统叫"bare"。

   **basic info（必须在 prompt 里，不可剥）：**
   - Task 定义 + 输出 JSON schema
   - 结构规则（framework invariants：每个 agent ≤1 次 / plan 非空 / flat order 等；text intake 已退役，chat/文本上传由 `workspace.persist_raw_upload` 直接落成 `[creative_brief]` 全局 artifact，plan 不再从 IntakeTextAgent 起步）
   - `allowed_ids`（**planner 可见**的 agent 名字列表 —— 注意「注册」与「planner 可见」是两个闸,现在**两个闸都按 `FW_CINE_CHAIN` 门控**:①**注册闸**:`agents/__init__.py::AGENT_REGISTRY` 默认 `FW_CINE_CHAIN=new` 只注册 **25 个**——classic 4（`_CLASSIC_CHAIN_DESCRIPTORS`={StoryAgent, ScreenplayAgent, KeyFrameAgent, VideoAgent})**根本不注册**,planner 和 `/api/assistant/execute` 都够不着;`FW_CINE_CHAIN=classic` 时才把这 4 个加回来 → 29 个（代码保留、env 可逆,不是物删,退役审计做完再 hard-delete。实验流水线 craft 并入 agents 后与 classic 链功能重叠,故 classic 默认退出注册）。**另:cine brain 里的 ComedyAgent 也已从注册表撤下**（代码已从本发行版移除）——7 个 cine brain 输出同一 StoryBrainOutput、共用同一 KeyframeSheet→ShotPrompt→Clip 下游、只有 system_prompt 不同,Comedy 只是"喜剧语气"这一味(NarrativeAgent 已覆盖)且从未被 execute,故退役;喜剧类 goal 现路由到 NarrativeAgent。所以 cine brain 现为 **6 个**（Narrative/Travelogue/Explainer/NewsBroadcast/Advertisement/Adaptation)。**再另:插图叙事 family 的 StorybookAgent（儿童 page-atomic 绘本 head）也已撤下注册**（代码已从本发行版移除）——儿童/低幼 register 不是结构差异,而是 IllustratedStoryAgent(agent_id `NarrationAgent`)从 brief 推断的**内容维度**(类比视觉媒介由 style_anchor 推断),两个近似 head 只会扰乱 LLM 路由,故合并成 IllustratedStoryAgent 单一插图叙事 head。**再另:StyleTransferAgent(视频风格迁移)也已撤下注册**（代码已从本发行版移除）——该功能不要了(题目+agents 双弃)且唯一后端 fal 已死,留着注册 = planner 可 route 到、一执行就 FAIL 的死 agent,故撤。**再另:MusicAgent 也未注册**（2026-07-20 用户决定「暂不考虑音乐」:fal 后端余额耗尽,Lyria 替代虽已接好但没有充值的 key,注册 = planner 可 route 到、一执行就 FAIL。**代码保留在 `agents/music/`**,`LYRIA_KEY` 有额度后把 import 和 `_BASE_DESCRIPTORS` 条目加回即可。**再另:AmbienceAgent 也已撤下注册**（2026-07-20,代码已从本发行版移除）——cine 链 Seedance `generate_audio` 原生自带环境音(再叠一轨=双层),且其唯一后端 fal stable-audio 已死,同 StyleTransfer 的"可路由必失败"病;illustrated 链的轻 foley 需求留待有后端(Lyria 氛围/自托管 AudioGen)再复活。②**可见闸**:`director_agent/router.py::_hidden_chain_ids()` 再从 catalog 滤——`new` 模式滤 classic（因已不注册,是冗余 no-op),`classic` 模式滤 cine 链（此时 29 全注册,靠这层把 cine 藏掉）。所以默认 planner 见 **25 个**;允许集以「当前 AGENT_REGISTRY − `_hidden_chain_ids()`」为准,不是固定数字）
   - **每个 agent 的完整 descriptor**（`AgentSpec` 的 `inputs / output_description / purpose_and_trigger` 三段，由 `render_catalog_entry()` 渲染成 ~1500 chars/agent × 20）—— 这**不是** scaffold，是告诉 planner "每个 agent 能干啥 / 吃啥 / 产啥" 的基本事实。跟"找人干活必须知道他能干啥"一个意思。

   **scaffold（已于 2026-09-02 从本代码库物理删除）：** 曾有三层可选拐杖——fewshots（`_PLAN_UPFRONT_FEWSHOTS` worked-pattern 示例）、routing policies（`_PLAN_UPFRONT_POLICIES` 明示规则）、topology（`FW_TOPOLOGY` 邻居 hint，`topology.py`）。它们把答案的一部分提前喂给模型、抬高路由准确率，且与 core-prompt LoRA 的训练 prompt 不一致；开关留着就反复被误用（实例：demo 部署时被默认打开，差点让后续切换 Qwen LoRA 时吃到 train/inference prompt 不一致）。故连同 `LlmSubAgentPlanner(fewshots=, policies=)` 参数、`FW_PLANNER_*` env、e2e 的 `--with-scaffolds` 一并删除；现在**路由 prompt 只有 bare CORE 一种**，准确率靠换更强的 router（Qwen 路由 LoRA）解决，不靠 prompt 拐杖。ablation 机制只存在于源仓库（非 release）。谈历史 ablation 数据时仍须写明 "(fewshots=X, policies=Y, topology=Z)" 三元组，禁止含糊说 "bare"。已知代价：Gemini 走 bare CORE 在平淡 brief 上 ~2/5 概率丢终结的 CompositorAgent（2026-09-02 实测 5 次采样 3/5 带；2026-09-08 复核：gemini-3.8-flash 在 34 个展台 run 里只丢 2 次≈6%，且已由下文的计划终结不变量兜底）——这是换 Qwen 路由的动机之一，不是重新加开关的理由。

   **训练 LoRA 的准则：** LoRA 推理时的 prompt = LoRA 训练时的 prompt。两边都必须给 basic info（包含 descriptor），不给相当于让 LoRA 靠 SFT 统计规律硬背"agent 能干啥"，是次优设计。训练时想学什么 scaffold-free 行为就只在训练 prompt 里剥那几个 scaffold flag，basic info 保留。

   **Demo-first 保底（2026-09-08 起，ECCV 展台"不出错"优先于科研一致性）：** 保底放在**代码**里而不是 prompt 里——两条 router 一视同仁，不碰 LoRA 的 bare CORE。①**计划结构不变量**（`director_agent/router.py::_plan_invariant_violations` / `_repair_plan_invariants`，2026-09-09 起由单条终结规则扩成七条）。每条都有**训练集 / 评测 GT 的全量证据**支撑，说的是「结构不完整的计划」，不是路由偏好：(1) 产出画面的计划必须以 CompositorAgent 收尾——包括 ClipAgent / VideoExtendAgent，也包括 IllustrationAgent（插图链的静帧要合成后才是视频：含它的链在 146/146 训练样本、45/45 评测 GT 里全部以 Compositor 收尾）和 classic 链的 VideoAgent；(2) CompositorAgent 一旦出现必须是最后一步（Gemini 会写 `… Compositor > Upscale`，130 hard 里 2 次）；(3) VoiceoverAgent 后必须有 AudioMixAgent（catalog 明说 VO 是 feed the audio-mix，缺了片子失声或丢 foley——236 clean 漏 10 次、130 hard 漏 6 次，是 Gemini 最大的一类系统性错误）；(4) 上传与 Intake 一致：附了 image/video/audio 就必须有对应 Intake 步，没附就不能出现该 Intake（后者执行必 FAIL，2026-09-03 rate probe 真跑过）——只在 upfront 检查（replan 时上传已被 intake，传 `None` 跳过）；(5) **创作头必须带上它的渲染尾**：story brain 的产物是中间规划文档（caption 自称 drives keyframe/storyboard/audio），停在那里访客拿到的是一个 JSON 而不是片子。证据：1475 条 v5 训练样本 + 458 条 v5 评测 GT 里，**0 条**终止于 story brain、**0 条**有 cine brain 却无 ClipAgent、**0 条**有 NarrationAgent 却无 Illustration+Narrator（终止 agent 只有 Compositor/Upscale/Highlight/VideoAnalysis/VideoExtend 五种）。Gemini 正是这样截断细题目的：2026-09-09 展台探针里 `a dog`/`一只猫`/`hello` 等 11 条各自只出一个 NarrativeAgent，全部没出片；把这 12 条真实计划喂给校验器，12 条全部被正确补全。修复是把渲染尾按 sheet→prompt→clip 的规范顺序插回头部之后。(6) **上传必须被用掉**：所有步骤都只是「摄取」（Intake* 登记文件、BriefEnricher 折进简报、Transcription/Translation 转成文本）的计划等于什么都没给访客——素材进了 workspace，没有任何一步把它渲染出来。证据：训练集 1475 条 + 评测 GT 458 条里**零条**是纯摄取步骤组成的。Gemini 正是在「传了文件 + 说了一句不构成任务的话」时这样回答（照片旁边写 `好看吗`、视频旁边写 `这个`），留出集 246 个样本里 17 条，全部是上传类。修复是按上传类型补语料里最保守的那条头（audio→NarrationAgent 走有声书 / image→BriefEnricher+NarrativeAgent 走图生短片 / video→VideoAnalysis+HighlightAgent 走集锦），再由规则 5 接上渲染尾、规则 1 收尾。**不误伤以 VideoAnalysisAgent 收尾的计划**（分析本身就是交付物，语料里 28 条训练 + 4 条 GT 这样结尾）。只在 upfront 检查——replan 的 tail 本来就是片段。(7) **出片必带字幕**：任何交付影片的计划都必须含 TranscriptionAgent，CompositorAgent 才有 cue 可烧。展台环境嘈杂到语音轨根本听不清,没有烧录字幕的片子等于没有对白;这条会改变计划形状（多插一步）,是最容易让人看计划时意外的一条。 流程：前两次采样违规就重采，最后一次违规则修复并记 warning（logged repair，不是 silent fix）。单测 46 条在 `tests/director/test_router_invariants.py`。**已知与路由评测 GT 的分歧**：规则 (1) 把 VideoExtend 也算 producer，所以 extend-only 计划会被补上 Compositor，而评测 GT 认为 raw extend 就是交付物——这是展台决定（harvest 优先取 `compositor_final`），改之前先想清楚。**范围**：这些不变量只覆盖「计划形状」。展台 129 个 run 里 35 个最终没出片，按原因拆分是：规则 5 目标 12 个（34%）、计划没问题但执行 FAIL 21 个（60%，其中 ShotPromptAgent 13 个，即 memory 里那条已定位未修的 PROHIBITED_CONTENT）、网关报错空计划 2 个。**路由类修复最多只能拿到三分之一**。**同日（2026-09-10）修掉的两处非路由问题，一并记此**：(a) **ShotPromptAgent 被 Gemini 儿童安全层拦**，占展台 27 次失败中的 17 次。根因精确到 Pass 1 的 system prompt 要求把 story 的 `look_description` **逐字复制**进输出——于是模型被要求原样输出一个六岁儿童的详细外貌，`finish_reason=PROHIBITED_CONTENT`、空返回、4 次重试全废。二分实证：清空该字段通过；年龄改 26 岁、身体细节全留也通过；只删「6岁」仍被拦；**六种软化措辞全部被拦**（含零身体部位、只剩服装那版）——所以触发条件是「儿童标记 × 任何外貌文本」，改写措辞无解。修法不是遮蔽而是**别让完整外貌穿过模型**：Pass 1 输出字段改成 `identity_tag`（≤15 字，性别+年龄段+一个标志物，明确禁止复述任何角色的身体/面部/肢体细节），这正是 Pass 2 本来就想要的（其 prompt 早写着「不展开完整外形描述」）。实测同一份故事 3/3 通过，整个 agent 端到端跑通、evaluator 结构校验 0 错，`[参考图]` 得到 `角色 xiao_tang：女童穿黄连衣裙`。(b) **replanner 一直看不到真实失败原因**：assistant 用 HTTP 404 表达 agent 失败、body 里才是真因，而 `api_client._request` 只把 body 记进日志、重新抛出原始 requests 异常，于是 director 写进 `failed_error` 的永远是 `404 Client Error…`。后果有两个：replanner 把内容拦截读成网络抖动、原样重试 3 次耗尽预算（2026-09-10 现场原文：「due to a transient HTTP connection/endpoint error (404 Client Error). Re-running…」）；以及 `REPLAN_TAIL_SYSTEM` 那套按 `[upstream_input_rejected]` **前缀匹配**的协议**从未生效过**。现改为：body 里带 `error` 字段时抛 `BackendAPIError`，消息以后端原文开头、HTTP 上下文附后；日志截断 300→2000。单测在 `tests/director/test_api_client_errors.py`。②**片长目标为主**（`agents/_shot_craft/brain_common.py::TARGET_RUNTIME_RULE`，`FW_STORY_TARGET_RUNTIME_SEC` 默认 60）：六个 cine brain 的规则 2 原先是"密度决定镜头数、取最少"，外加一张 30–45s 的复杂度表，结果一句话题目一律 3×15s=45s（32 个 run 里 31 个），与同一 prompt 开头的 "1-2 min" 自相矛盾；现改为镜头数 = ⌈目标 ÷ 15⌉，密度只决定每个镜头拍什么，用户提供的语音或 brief 自述的时长仍可覆盖。③若将来要给 Gemini 加专属约束块，只能按**模型 id** 判定（路由模型 ≠ LoRA 时附加），不能用 env 开关；few-shots 仍不采用——结构性问题一律用校验器解决。④**展台前缀方案已被否决，不要再加**（2026-09-09 试过并撤回，`demo/dispatcher.py` 顶部留了长注释说明原因）：曾把访客原句包成 `Make a short film: {goal}` 再交给 director。它确实有效（67 条展台输入 × 3 采样，gemini-3.8-flash：**运行时口径 150/201=74.6% → 195/201=97.0%**；事后放宽 film_ok 重算是 80.6% → 100%，两个数都要写清楚是哪个口径，别只报后者），但有三处致命问题：(a) **会泄漏**——`slot.submit()` 把它当 `sender_type=user` 发进去，看板走 `/api/messages/list` 原样透传，投影上访客自己的气泡会显示 `Make a short film: hello`；(b) **污染简报**——`/api/messages/create` 会把任何用户消息落成 `[creative_brief]` 全局 artifact，于是所有下游内容 agent 读到的 brief 字面上以 `Make a short film: ` 开头；(c) **压塌路由**——TravelogueAgent 从 18 个样本掉到 1 个（`长城`/`下雨的城市` 全被改判成 Narrative），且会覆盖上传的明确意图（「用我的录音做插画有声书」3/3 变成 cine 链）。四种前缀的消融（`evals/director_routing/frame_ablation.py`）显示塌缩来自 **short film 这个类型词**而非加前缀本身：中性措辞（`Produce a finished, watchable video…`）能拿 97.0% 且 Travelogue 保持 19 个。即便如此仍不采用——(a)(b) 与措辞无关。替代方案是上面的**规则 5**，实测（无前缀、gemini-3.8-flash）：原 67 题 **75.6% → 98.5%**，另出 82 条**从未参与设计的留出题** **66.3% → 88.2%**，两组 story-only 均归零，且**创作头分布修复前后完全不变**（留出集 Narrative 125→125 / Travelogue 9→9 / Explainer 6→6 / News 6→6 / Ad 6→6 / Adaptation 7→7 / Narration 22→22）。留出集残余 12/246（规则 6 生效后，此前是 29）：9 条是 `IntakeVideo > VideoAnalysis`（训练集里 VideoAnalysis 本就是合法终点，属评测指标误判）、3 条是三次重采都空的计划（Gemini 脱离 JSON 改用共情散文，窄但确定性，见下）。扣掉指标误判是 234/237 = 98.7%。**方法论口径**：`booth_ok` 只衡量「计划形状」，不代表真出片；且 CompositorAgent 收尾本身就是校验器强制的，别把它算成模型的功劳。 ⑤**路由评测口径与脚本**（`evals/director_routing/`：`route_eval.py` 严格/宽松双指标、`booth_eval.py` 展台分布 + 修复前后对照、`frame_ablation.py` 前缀消融；case 文件在 `cases/`。脚本与 case 文件**已入库**；只有 `results/` 和 `evals/sub-agents/` 这些跑测产物仍被忽略）：gemini-3.8-flash 在 v5 clean 236 上 strict 80–84%、按「能否正确执行」的宽松口径 84–89%（含校验器）；Qwen LoRA strict 93.6%。差距大头是 LoRA 背下来的规范顺序（Upscale/Transcription 先后、有图先 BriefEnricher），**不是任务类型或模态覆盖**——60 个 shape、6 种模态组合（TEXT/IMG/VID/AUD/IMG+VID/IMG+AUD）Gemini 全都能路由到可执行的链。网关上 `gemini-3.8-pro` 与 `gemini-3-pro-preview` 都是 404，换更强 Gemini 这条路走不通；`.env` 没设 `DIRECTOR_MEMORY_MODEL`，所以网关抖动时没有备用模型（真实 run 里有 2 次因此空计划），设成 `gemini-2.5-flash` 即可启用已有的 fallback。

## 核心数据流

```
用户消息 → Director Upfront planner 生成整条 PlanStep array
        → 一次 POST /api/plan-stack/modify 批量建 PlanStep + 挂进 Plan Stack
        → Director 按 execution pointer 顺序调 POST /api/assistant/execute {agent_id, step_id}
        → Assistant.execute_agent_for_step(agent_id, step_id)
        → build_execution_inputs（InputResolver 在 global_memory caption index 上语义召回 → resolved_artifacts dict）
        → descriptor.build_input(step_id, resolved_artifacts) → typed_input
        → LLMBaseAgent pipeline → evaluator → materializer（媒体类）
        → Workspace 落盘 → 回到 Director：FAILED 走 replan-or-halt（见本文开头：没有 retry、没有 skip），否则 advance_execution_pointer

注意：execute HTTP body 只有 agent_id + step_id。任何用户原始输入（text/image/video/audio）必须**先**经
`POST /api/workspace/upload` + 跑对应 IntakeXxxAgent 落成 caption-rich workspace artifact，再由
InputResolver 通过 caption index 召回。
```

## 模型约束（强约束）

- **图片生成禁止用 flux**。**全线默认 Gemini @2K（2026-07-21 起默认）**：OpenAI gpt-image-2 账号 billing-dead,所有生图路径统一 `GeminiImageService` 直连 Google `gemini-3-pro-image-preview`（nano-banana-pro 线;CF AI Gateway native-Gemini Worker,`GEMINI_API_KEY` + `GEMINI_BASE_URL`;model 从 `INFERENCE_IMAGE_MODEL` 读,分辨率从 `FW_GEMINI_IMAGE_RESOLUTION`（=2K）读）。各路径：
  - **`agents/keyframe_sheet/` 等 (Director / cine pipeline)**：`select_image_service()` 默认 `gemini`（`.env` 亦显式 `FW_IMAGE_BACKEND=gemini`）；审-修环 `select_repair_image_service()` **跟随主渲染**（同后端修复防风格漂,不再单独钉死）。
  - **`agents/illustration/` 等插图路径**：`select_illustration_image_service()` 本就默认 Gemini（model 可由 `FW_ILLUSTRATION_IMAGE_MODEL` 覆盖）。
  - **历史结论留档（billing 复活后先重跑 A/B 再考虑切回）**：saiweng 水墨 A/B 曾实证 gpt-image-2 写意更厚 + 跨格 identity-lock 更稳;另 **Gemini 安全层会硬拦暗黑/暴力分镜**——暗黑剧情在现默认下可能吃 refusal,是已知代价。`FW_IMAGE_BACKEND=openai` 保留为逃生门。**`FalImageService` 已删除**（fal 退役）。
- **视频生成 backend**：
  - `inference/generation/video_generators/service.py` — **默认 ARK/Seedance**（`ArkVideoService`，ByteDance 官方 Volcano ARK 直连，model 由 `.env::ARK_VIDEO_MODEL` 决定，当前 `doubao-seedance-2-5-260628`，env `ARK_API_KEY`（**可逗号分隔多把 key = 多个 ARK 账号**，每个 job 投给当前未完成任务最少的那个账号 = 均衡队列深度。注意 ARK **不会拒绝**超过账号 并发数（新账号 3）的任务，只是排进服务端队列，所以本地不做限流——压着不提交只会让排队起步更晚；某个账号提交被拒（欠费等）自动切下一个，全挂才抛错；轮询必须用提交成功的那把 key，因为 task 属于该账号，下载 URL 是预签名的不需要 key） / `ARK_BASE_URL` / `ARK_VIDEO_MODEL`，submit→poll→download：`[Image N]→@图片N` 多图引用 + 原生 foley + 480p），Hunyuan / Wavespeed 备用。`generate_audio=True` 是**强约束**（Seedance 原生 foley + 口型同步对白是刚需，禁止为躲字幕关掉它）。**字幕**：官方明确"无法 100% 避免、无 API 参数可关"，只能降概率（中文负向提示 + 参考图去文字 + 优先横屏）。由 `FW_VIDEO_BACKEND` env 切换：
  - `FW_VIDEO_BACKEND=ark`（**代码默认**；`seedance` / `volcano` 同义）→ `ArkVideoService`，model 从 `.env::ARK_VIDEO_MODEL` 读（当前 `doubao-seedance-2-5-260628`）。cine 的 ClipAgent 与经典 VideoAgent 现在都默认走它。
  - `FW_VIDEO_BACKEND=veo` → `VeoVideoService`（Google Veo 3.1 fast，单参考帧 i2v，≤8s，音频原生常开不可关）。这是已发表 baseline（Anim-Director / MovieAgent）用的同一条视频后端，留着是为了在**完全相同的媒体栈**上比较，只让编排方式不同。key/base 缺省回落到 `GEMINI_API_KEY` / `GEMINI_BASE_URL`。
  - `FW_VIDEO_BACKEND=hunyuan` → `HunyuanVideoService`，POST 到 `http://<node>:<port>/i2v`，端点 URL 来自 `HUNYUAN_VIDEO_ENDPOINT_URL`。仅评测 baseline 场景显式设这个值；production 不走这条。注意 Hunyuan I2V 训练分布 cap 在 ≈5s（129 frames @ 24fps），10s/15s 不支持——只对它做对比时才会触到这个限制。
  - `FW_VIDEO_BACKEND=wavespeed` → `WavespeedVideoService` 备用通路。
  实现见 `inference/generation/video_generators/service.py`，由 `select_video_service()` 在 `FW_USE_REAL_MEDIA_GEN=1` 时根据 `FW_VIDEO_BACKEND` 选中（默认 ark）。**`FalVideoService`（fal/Kling）已删除**（fal 退役）；它承载的 Kling 风格提示词合成 `_compose_prompt` 已抽成模块级 `_compose_video_prompt`，由 ARK / Hunyuan / Wavespeed 复用。
- **其余媒体后端 + fal 当前范围**：TTS→`GeminiTTSService`、STT→**默认 `GeminiTranscriptionService`（段级时间戳,Gemini 音频多模态,`select_transcription_service` 默认;OpenAI Whisper 两个账号都没额度/401、fal 已删,故切 Gemini）**;`FW_STT_BACKEND=openai` opt-in 回 `OpenAITranscriptionService`（word-level 时间戳,最精,需 OpenAI billing）、upscale→`SeedVRSelfHostUpscaleService`。**fal 已全局退役**（余额耗尽）——凡有 Gemini / OpenAI / ARK / SeedVR 替代的（image / video / tts / stt / upscale）全部切走，对应的 `Fal{Image,Video,Transcription,Upscale}Service` 类已删除。**fal 残余**：music 的 legacy fallback（`select_audio_service`：`LYRIA_KEY` 未设时 → `FalAudioService`，账号已耗尽实际不可用）。music 的真替代已接：**`LYRIA_KEY`（真 Google API key,非 CF 网关 token）设了就走 `GeminiLyriaMusicService`**（Google Lyria RealTime,Live API WebSocket 直连;CF 网关不转 WS、cfut token 过不了 Google 鉴权,已实测）。**AmbienceAgent 已退役撤注册**（2026-07-20:cine 链 Seedance 原生音频自带环境音,再叠一轨=双层;insert 链的轻 foley 需求留待有后端再复活;代码已从本发行版移除）。style-transfer 也已退役（`StyleTransferAgent` 撤注册）。`fal_helpers` 保留两个原因：music fallback 用它的 `fal_subscribe` / `extract_fal_media_url` / `http_download_bytes`，以及 image / video / audio 三个 service 都继承它的 `LazyHttpxClientMixin`（与 fal 无关的 httpx 懒加载）。`FalVideoEditService` 与 `select_video_edit_service` 已随 StyleTransferAgent 一并删除。详见 `inference/MODELS.md`。
- API 表和前端页面里关于模型的描述必须跟 `.env` + 代码实际使用的一致，不要写错。

## 给 AI 的工作提示

- 改代码前先 `Read` 目标文件 + 同目录测试，不要凭直觉。
- 新增能力时优先复用 `inference/` 已有 client / generator，不要自己起 HTTP 调用。
- 写新 agent 照抄 `agents/example_agent/` 结构。
- 不要为新模块写 README；要写"给 AI 看的局部说明"就放 `CLAUDE.md`。
- **讨论设计 / 重构问题时不要偏袒现有代码**。用户质疑一个写法时，先**诚实**评估他的质疑是否成立（通常成立），而不是反射性地为现状辩护。现有代码只是上一次决策的产物，不是真理；"现在就是这么写的"不构成"应该继续这么写"的理由。同样适用于现有文档 / 注释 / CLAUDE.md 自己 —— 如果发现 stale，就地修，不要装没看见。
- **优先用有效的根因解法，不要堆补丁**。遇到问题先问"最简单、最有效的解法是什么"，而不是在一个有缺陷的机制上不断叠加指令 / 兜底 / monkeypatch 去掩盖症状。补丁让症状暂时消失，但机制还是错的，下一个补丁迟早再来。例（本仓库）：与其给 Seedance 喂一张网格图 + 用提示词求它"把第 N 格当时序"（模型根本不这么解析）+ 再用负向词压住烧进去的编号——根因解法是 **per-panel = per-call**（一格一次调用，时序天然确定）。验证同理：能真跑就真跑，不要用一串 monkeypatch 拼"近似验证"。
