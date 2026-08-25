# agents/keyframe_sheet — 给 AI 的局部说明

Sheet-model keyframe agent:per-entity 多视图 identity ANCHOR 卡 + per-shot 多格 STORYBOARD SHEET。是 `sub_agents/keyframe` CRAFT 的 agents/ 集成形态(brain → **KeyframeSheet** → ShotPrompt → Clip 这条 cine 链的一环;`FW_CINE_CHAIN=new` 默认链)。

## VLM 审-修自愈环(`audit/` + materializer)

从 `sub_agents/keyframe_evaluator` 调试沙盒**重吸收**的自愈 craft,**刻意砍到 2 个维度**(sub_agents 的 R01-R18 太多):① anchor 是否符合 look_description + 文化/setting 背景;② shots(每格的角色/场景)是否 follow 各自 anchor(身份一致)。其余(laterality/anatomy/prop 连续性…)暂不搬,源仍在 sub_agents,日后某缺陷模式值得再单独 re-absorb。**默认关**,opt-in。

- **家在 materializer 内,不在 L3/evaluator** —— 只有 materializer 同时握着:① 渲染出的**字节**、② grid 几何 + 每格 characters_present/location ref、③ VLM。framework 没有 post-materialize 钩子;evaluator 跑在 materialize 之前(那时字节还不存在)。
- **`audit/{rules,schema,engine}.py`**:`schema` 从 sub_agents 逐字 cp;`rules.py` 砍成 2 条(`R_anchor_fidelity` / `R_shot_follows_anchor`);`engine.py` port 后改了两处 —— 去掉 `from .. import DEFAULT_LLM_MODEL`(materializer 总注入 `llm=self._vlm`)+ 去掉指向已删 R-id 的 kind-drop 集 / laterality facing 提示。`distill.py` **故意不 cp**(规则生长是沙盒 dev 活动)。
- **核心不变量:外科式修复,永不重 roll 整张** —— 单格 i2i 重绘(裁格 + anchor 当 identity ref)/ anchor 失败则单 anchor 重渲。重 roll 会重生已经对的格。**2 维度集无 `flip_eligible` 规则 → 无 flip 路径**(VLM 若误返 flip_panel=true,`_validate` 会重置成 i2i)。
- **修复在内存字节上做,persist 之前**;healed 字节覆盖 `self._pending` 里对应 MediaAsset.data(不重复 append)。**hybrid seed(idx-0)取修复后的字节**,否则缺陷顺 continuity ref 传染后续 shot。
- **残留 blocking(修不掉 / 非 panel-localizable)记日志、不 raise** —— raise 会触发整包 LLM 重规划 = 整张重 roll(禁止)。
- **VLM + 修复服务走 DI**(descriptor `service_factories`),不进 `MaterializeContext` 契约。**单格 i2i 修复后端钉死 gpt-image-2**(`select_repair_image_service`),即调试这套规则时的同一后端;主渲染仍走 `select_image_service`(Gemini/Fal)。
- **ground-truth shim 用 producer 自己的输出搭**(loose-in §7):`look_description`←anchor.prompt_summary、`style_anchor`←style_notes;**producer 不携带 setting/world 文本 → 文化背景检查在退化 spec 上跑、会 WARN**(不静默通过)。
- **kind 映射:** agents/ 用 `prop`,engine 按 kind 选 anchor 的 HARD-RULE 措辞(character/product/location)用 `product` —— materializer 调 `evaluate_anchor` 前把 `prop→product`,让 prop 卡按"干净物体卡、无人无景"评而非按人物评。

### env 开关
- `FW_KEYFRAME_SHEET_AUDIT=1` 开审计(默认 0 → 渲染路径字节不变)
- `FW_KEYFRAME_SHEET_AUDIT_STORYBOARD=0` 单关 storyboard 审计(默认 1)
- `FW_KEYFRAME_SHEET_AUDIT_MAX_ATTEMPTS`(默认 3)
- `FW_KEYFRAME_SHEET_AUDIT_LLM` 审计 VLM 模型(默认 LLMClient 默认)

### 故意没搬(架构性)
**resume-skip**(先评已有渲染、过了就不重渲)**不能搬** —— materializer 是纯内存生成器,persist 在它返回之后才发生,它看不到磁盘路径。不糊弄(塞 side-channel cache 目录是补丁)。真要省成本,正解是框架级 resumable-materialize(单独、需人批)。
