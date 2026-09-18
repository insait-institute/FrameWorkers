# Visual output troubleshooting — 画面问题排错手册

> **What this is (English summary).** When a generated film comes out wrong on
> screen — broken anatomy, invented text on signs and icons, arrows pointing
> the wrong way, colour drifting between shots, a storyboard refused by a
> safety filter — the cause is usually one of a dozen recurring failure modes
> with a known root cause and a known fix. This file catalogues them. Each
> entry gives the symptom, the root cause, the fix (with the code location
> where one exists), and whether it is fixed or merely mitigated. The last
> section is a symptom lookup table. The body is in Chinese.
>
> 范围:keyframe / storyboard 生成(anchor + storyboard sheet,见 `agents/keyframe_sheet/`)与视频阶段(r2v)里**画面层**反复出现的问题、根因、修法、状态。
> 标注:**[实测]** = 有复现和代码位置;**[经验]** = 早先片子的实践结论,point-in-time、改代码前请对当前源码复核。
> **注意模型归属**:标 gpt-image-2 的条目是当时的默认图像后端;现在默认是 Gemini(`FW_IMAGE_BACKEND=gemini`),gpt-image-2 只剩逃生门。症状通常跨模型复现,但**具体的安全过滤行为按模型不同**——Gemini 的安全层拦的是暗黑/暴力和儿童外貌描写,见 E2/E3。
> 总原则(见 `CLAUDE.md`):**根因解法 > 堆补丁**;**对内严控对外宽进**;能真跑就真跑。

---

## A. 角色 / 解剖(anatomy)

### A1. 断手 / 悬空肢体(disembodied / floating limbs)— [实测]
- **症状**:手部动作近景里,被冲洗 / 操作的手**没有手臂连到人**,像凭空伸出的"断手"(手部特写镜头里最明显)。儿童向科普片里尤其瘆人。
- **根因**:gpt-image-2 画"手部动作特写"时,若提示词没把手锚定到手臂/人身,就生成无主的浮空手。`_SHOT_PLAN_SYSTEM` 的 PLACEMENT 槽原本只锁比例、没禁断肢。
- **修法(代码)**:storyboard 规划 prompt(现 `agents/keyframe_sheet/agent.py`)PLACEMENT 槽加 **"NO DISEMBODIED LIMBS"** 全局约束(手/肢必须连前臂/袖口入画、绝不浮空)。
- **状态**:✅ 已修(全局,所有片子受益)。

### A2. 手部解剖畸形(malformed hands / 手指纠缠)— [实测]
- **症状**:手指数目不对、双手交叠近景手指打结(连续两个手部特写镜头)。**连上手臂≠手指正确**。
- **根因**:gpt-image-2 固有弱项,**双手交叠的大特写**最易崩。
- **修法 / 缓解**:① 开 **VLM 审-修环**(`FW_KEYFRAME_SHEET_AUDIT=1`,见 `agents/keyframe_sheet/audit/`):整张评估 → 对违规 panel 局部 i2i 修复,最多 3 轮;② 更可靠是**避开双手交叠大特写**(中景化、细节交图标)——不让模型画它画不好的东西(根因思路)。
- **状态**:⚠️ 模型天花板,只能缓解;审核能显著收敛、非 100%。

### A3. 多腿 / 多足(extra legs)— [经验]
- **症状**:一部寓言短片里**马多了一条腿 / 多一个足端**。
- **关键教训(定位 origin)**:缺陷**可能源上游 storyboard,也可能视频阶段自引入**。该片实测 = **storyboard 干净(2 腿)、是视频自造了第 3 足端**(曾误判成 storyboard 的锅)。**看到先查 storyboard 定位来源**:
  - 源在 storyboard → keyframe 层 i2i 局部修(~$0.04),远胜视频 regen(贵 + 随机 + 治标);
  - 视频自引入 → 是视频模型天花板,上游修不了。
- **修法**:在 keyframe / storyboard evaluator 的 `check_structure` 里加 anatomy 规则,让畸形触发 rework 而不是流到视频阶段。

### A4. 多角色串脸 / 比例错位 — [通用]
- **症状**:同框多角色五官互窜、比例失衡。
- **修法**:每角色独立 anchor(身份锚)+ shot_prompt `[约束]` 段写"多角色同框五官/比例/发型独立、不串脸"。anchor 格式见 F3。

---

## B. 文字幻觉(text hallucination)

### B1. Seedance 给图标 callout 脑补错别字 — [实测]
- **症状**:storyboard 本是**无字象形图标**,但 Seedance 视频里在图标气泡上**自己加了错别字**:某科普片的洗手镜头把"肥皂水"写成"肥毛水";另一镜整块乱码信息图"消毒 inedrutal"+ 一段乱码中文。
- **根因**:Seedance(audio/video gen)倾向把**"callout 气泡"式图标**脑补成带文字标签;自明象形图标(心形+箭头、瓶子、针筒)不招字。**与 storyboard 是否带字无关——是 Seedance 加的**。
- **修法 / 缓解**:① 重 roll 该镜(随机,可能甩掉、也可能换处再犯);② storyboard 用**更自明、不像标签 callout 的象形**降低诱导;③ 官方负向词(中文"保持无字幕")降概率,无参数可 100% 关。
- **状态**:⚠️ Seedance 天花板,缓解为主。

### B2. 画面内出现不该有的文字 / 数字 — [实测 + 通用]
- **铁律**:科普 / 无字幕片**画面内不得出现任何文字 / 字母 / 数字**(含 "15分钟""5厘米""24小时""口诀"等)。所有文字与数字交给**旁白 + 画面下方字幕**;画面只用形象 / 图标 / 符号(沙漏=时长、心形+外向箭头=挤压方向、✓/✗)。
- **落地**:写进 story 的 brief `[硬约束]` + storyboard 提示词;storyboard 网格的白色分格编号是**索引、不是画面内容**,shot_prompt 明令"视频中不得再现编号/文字/网格线"。

### B3. 字幕烧录 — [经验]
- Seedance 原生 foley 必须保留(`generate_audio=True`),但字幕"官方无参数关、无法 100% 避免";只能**中文负向 + 去文字 refs + 横屏**降概率。下游另有受控字幕(SubtitleAgent / NarrationAgent 烧)。

---

## C. 方向 / 语义错误

### C1. 挤压 / 方向箭头画反 — [实测]
- **症状**:某科普片的伤口冲洗镜头,"从靠近心脏侧**向外**挤压"被画成**朝心脏**方向(医学上反而把污物往体内推)。
- **根因**:**渲染错误,非提示词错**——提示词写对了("from heart-side outward"),gpt-image-2 把箭头方向画反/画歧义。
- **修法**:给该镜 `shot.audit_notes` 注入**强方向指令**(心形图标在近心端、箭头一律由近心侧指向手指/伤口外侧、绝不反向),planner 读 audit_notes 重渲。
- **教训**:方向/左右这种**强语义**别指望模型一次到位;提示词要写到不可反读 + 必要时 audit_notes 加码。

### C2. ✗/✓ 语义反转、把正确步骤打 ✗ — [实测]
- **症状**:某科普片的误区段落"打了疫苗≠不用管伤口",storyboard 把**"冲洗消毒"和"疫苗"两个正确步骤都打了红 ✗**,与旁白"二者缺一不可"矛盾,普通观众读成"别冲洗、别打针"——把全片最致命错误教反。同镜内 panel 之间 ✓/✗ 还自相矛盾。
- **根因**:"X 单独不够"这类**抽象双重否定**用 ✗ 符号化天然易反读。
- **修法(brief 层 + ✗/✓ 铁律)**:① **✓ 只叠正确做法、✗ 只叠明确错误物品/错误想法;任何正确步骤(冲/消/就医/打针)全片任何画面绝不被 ✗**;同镜 ✓/✗ 不得反转。② 该段改**纯正向**:画"冲洗消毒盾 + 疫苗盾各 ✓、缺一不可",只对"只做一项→盾牌缺口→失败"打 ✗。
- **状态**:✅ 写进 brief `[硬约束]`;v3 storyboard + 视频验证通过。

---

## D. 风格 / 一致性

### D1. 重渲镜头画风 / 调色漂移 — [实测]
- **症状**:单独重渲中间几个镜头后,画风/调色跟原批次不一致(偏暖、偏饱和)。
- **根因**:每次重渲都是一次全新生成,即便拿首镜当种子也会漂;且**批次后单独重渲的镜头天然"看着是新渲的"**。
- **修法 / 缓解**:① 重渲用**和原批次完全相同的方法**(非 audit 单次渲染 + 同一首镜调色种子);② 要 100% 一致只能**整片一起重渲**;③ 漂移幅度大时查 location/style anchor(见 D2)。

### D2. location anchor 调色不符 style_anchor — [实测]
- **症状**:全片 style_anchor 是"浅蓝/浅绿/米白冷调",但某个室内 location anchor 渲成了**暖木家居**,用它的镜头全部继承暖色。
- **根因**:该 location 的 `look_description` **没写 palette** → anchor 渲染默认"普通家居=暖木"。**暖冷不一致的源头在 location anchor,不是镜头重渲**。
- **修法**:把冷调 palette **钉进 `look_description`**(浅蓝/浅绿/米白、扁平清爽、禁暖木写实),重渲该 anchor → 下游镜头自动转冷。
- **教训**:画风一致性问题先查 **anchor**(身份/场景的"唯一权威")是否本身就偏了,再谈镜头。

### D3. 视觉媒介由 style_anchor 决定,别硬编码 — [经验]
- 写实 / 动漫 / 绘本 / 3D 由 `story.style_anchor` 决定;已删 6+ 处"写实 / NOT anime"硬编码,别加回。回归风险:**style_anchor 必须写明媒介**,否则模型按训练偏置默认西方/写实。

---

## E. 安全 / 内容过滤

### E1. Seedance ARK "真人隐私"过滤拦写实 anchor — [经验]
- **症状**:r2v 把**写实 / 真人感 anchor** 当隐私内容拦掉(`InputImageSensitiveContentDetected`,HTTP 400)。
- **影响选型**:一部密室推理片**特意做成彩色漫画插画、而非写实**——写实感 anchor 会被该过滤误拦(虚构角色并非真人),明确 stylized 的才能通过。
- **修法**:① 改风格为明确 stylized(漫画 / 插画 / 水墨 / 3D 卡通);② 或换 backend(`FW_VIDEO_BACKEND=veo` — Veo 的人物过滤宽松得多);③ 或走 t2v。

### E2. 图像模型的暴力安全过滤拦整张 storyboard — [经验 + 通用]
- **症状**:storyboard 含明显暴力 / 血腥时,图像模型的安全过滤**拒整张 sheet**(该镜丢图又丢视频)。gpt-image-2 与 Gemini 都会,Gemini 对暗黑题材更严。
- **缓解**:storyboard 提示词用**电影化克制**(以张力/动势/阴影/余波/反应暗示冲突,不写露骨血腥词);**多 panel sheet 上下文稀释**单格暴力词,比单 panel solo 更不易触发。A/B 实测印证。

---

### E3. Gemini 安全层拦「儿童 × 外貌描写」— [实测]
- **症状**:故事里有儿童角色时,ShotPromptAgent 的 Pass 1 返回空,`finish_reason=PROHIBITED_CONTENT`,重试全废。
- **根因**:Pass 1 曾要求把角色的 `look_description` **逐字复制**进输出,于是模型被要求原样写出一个六岁儿童的详细外貌。
- **二分实证**:清空该字段通过;年龄改成 26 岁、身体细节全留也通过;只删「6岁」仍被拦;**六种软化措辞全部被拦**(含零身体部位、只剩服装那版)。触发条件是「儿童标记 × 任何外貌文本」,**改写措辞无解**。
- **修法(代码)**:别让完整外貌穿过模型。Pass 1 的输出字段改成 `identity_tag`(≤15 字,性别+年龄段+一个标志物,明确禁止复述身体/面部/肢体细节)——这本来就是 Pass 2 想要的粒度。
- **状态**:✅ 已修(2026-09-10)。

---

## F. 架构 / 跨 agent 契约(影响图像)

### F1. narrator 角色泄漏(白渲 anchor + 入画风险)— [实测]
- **症状**:story agent 给"说书人/旁白"造了 narrator 角色,却把它塞进 panel 的 `characters_present` → keyframe **白渲一张说书人定妆图**(浪费 gpt-image-2),shot_prompt 还把它列进"出场角色"+ 拿它 anchor 当 ref → **到视频阶段有把旁白者画进画面的风险**。
- **根因**:`characters_present` 被重载("可见在场" vs "合法说话人"),画外 narrator 不该被当可见角色。
- **修法(代码)**:story schema(现 `agents/_shot_craft/story_schema.py`)给 `Character` 加 **`on_screen: bool`**(默认 True;voice-only narrator=False)。keyframe 跳过 `on_screen=False` 的 anchor;shot_prompt 不列其为出场角色。回归测试在 keyframe/shot_prompt invariants。
- **状态**:✅ 已修(+ 区分:第一人称内心独白说话者仍 on_screen=True、只是台词走画外)。

### F2. anchor = 单张无标签 2 视图 — [经验]
- 角色 anchor = **单张、无方向标签、2 视图(FACE 头肩特写 + 全身)**,storyboard / video 共用;多角度转盘会被视频模型读成多个主体。

### F3. 多图 storyboard ≠ 时序(simultaneous identity refs)— [经验]
- Veo / Seedance / HappyHorse 把多图都当**同时的身份参考**,**不会**把多格 storyboard 解析成时序。所以时序靠 shot_prompt 的 `[镜头]/[时间轴]` **文本**承载;真要逐格确定性时序 → **per-panel = per-call**(一格一调用)。

### F4. 图像 backend 选型 — [经验]
- **禁用 flux**(强约束)。
- `agents/`(Director pipeline)→ 直连 Gemini image。
- 审-修环 `select_repair_image_service()` 跟随主渲染后端;**gpt-image-2**(`FW_IMAGE_BACKEND=openai`)保留为逃生门(历史 A/B:水墨/插画风格更厚 + i2i identity-lock 更稳)。

---

## 排错快查(symptom → 先看哪)
| 症状 | 先查 | 大概率根因 |
|---|---|---|
| 断手 / 浮空手 | planner PLACEMENT 约束 | 没禁断肢(A1) |
| 手指畸形 | 是否开 audit / 是否大特写 | 模型弱项(A2),避特写 |
| 多腿多足 | storyboard 干不干净 | 多半视频自引入(A3) |
| 图标上有错字 | 是 storyboard 带字还是视频加的 | 多半 Seedance 脑补(B1) |
| 画面有不该有的文字数字 | brief `[硬约束]` + shot_prompt 约束 | 没交给字幕(B2) |
| 箭头/方向反 | shot_prompt 文本 + audit_notes | 渲染反读,需加码(C1) |
| ✗ 压在正确步骤上 | brief ✗/✓ 铁律 | 双重否定符号化(C2) |
| 画风/调色不一致 | location/style anchor 本身 | anchor 偏色(D2)或单独重渲漂移(D1) |
| 写实 anchor 被 r2v 拒 | style_anchor 媒介 | 真人过滤(E1),改 stylized |
| 整张 storyboard 被拒 | 暴力词强度 | gpt-image-2 安全过滤(E2),克制 |
| 白渲了不出镜的角色 | story `characters_present` / `on_screen` | narrator 泄漏(F1) |
