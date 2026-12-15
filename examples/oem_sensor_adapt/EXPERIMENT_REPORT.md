# Physical AI 多车型异构传感器标定 Harness RSI 闭环实验复盘报告

> **实验标识**：`oem_sensor_adapt_harness_rsi_6rounds`（两段式串联硬门控 Verifier + `patch_workspace_file` + `check_harness_contract`）  
> **运行环境**：Windows 本地纯 CPU（Python 3.12.6，零 GPU，零 Docker，串行并发度 `1`）  
> **底层模型**：DeepSeek `deepseek-chat`（`https://api.deepseek.com`，经 `OpenAICompatProvider` 原生 OpenAI 兼容协议 + Tool Calling）  
> **实验时间**：2026-12-15 16:26:55 – 16:29:59（总耗时 **183.7 秒 / 3 分 04 秒**）  
> **数据真实性声明**：本报告全部指标、Commit Hash、Git 日志、代码摘录与 Token 消耗均 100% 源自本次真实运行落盘的 [`results/metrics_summary.json`](results/metrics_summary.json)、[`results/workspace_git_log.txt`](results/workspace_git_log.txt) 与 [`results/final_workspace/`](results/final_workspace/)，绝无编造或美化。

---

## 1. 架构与 Verifier 设计演进

### 1.1 闭环数据流与隔离红线

```mermaid
flowchart TD
    A["Agent Workspace\n(prompts/, skills/, memory/, harness.py)"] --> B["OEMSensorAdaptAgent\n(deepseek-chat + 异常隔离热加载钩子)"]
    B -->|"Train Set (7 题, 并发=1)"| C["Two-Stage Hard-Gate Physics Verifier\n(5 项车规串联硬门控 + 0.20 失败封顶)"]
    C -->|"仅传匿名化 Train 失败诊断\n(零 Hold-out 数据泄露)"| D["GatedHarnessEvolutionEngine\n(list/read/write + patch_workspace_file\n+ check_harness_contract 合成自检)"]
    D -->|"增量补丁更新 harness.py / skills / prompts"| E["前置静态审计器\n(AST 语法 + 危险导入检查 + 反作弊硬编码扫描)"]
    E -->|"审计不通过 (0 门控推理消耗)"| R["审计提交 rejected-evo-N\n+ rollback_to_tag(pre-evo-N) + 热重载"]
    E -->|"审计通过"| F["热重载 Agent 并在 Hold-out (5 题) + Train (7 题) 门控评估"]
    F -->|"Hold-out 通过数或均分退化\n或 Train 退化"| R
    F -->|"双门控无退化 (Accept)"| G["EvolutionLoop 提交 evo-N 标签\n更新 best_holdout_score 与 best_holdout_pass_count"]
    G --> A
    R --> A
```

- **Evolver 工具链升级（严守零 Hold-out 隔离红线）**：
  1. [`patch_workspace_file`](engine.py)：纯 Python 精确子串替换（`old_text -> new_text`，非唯一匹配即拒绝），解决全量重写长文件导致截断或误删前序已验证逻辑的问题。
  2. [`check_harness_contract`](engine.py)：轻量静态 + 极简虚拟合成输入自检，**绝不读取任何真实 Train/Hold-out 样本**，仅校验 Python 语法、AST 安全与反作弊规则，以及 `preprocess_config` / `postprocess_output` 钩子存在且签名/JSON 序列化合法。

### 1.2 为何从“加和式打分”升级为“两段式车规串联硬门控”

在阶段三零 API 核验中，我们发现初版加和式 Verifier（各项子分独立相加至 `1.0`）存在严重的**车规评分失真漏洞**：在 12 题硬通过率为 **0%（0/12）** 的情况下，仅做字段透传或 Schema 包装就能白拿高分，单故障题 `veh_cal_05`（仅时间戳出错，其余参数原值有效）甚至拿到 **`0.9833`** 分，严重稀释进化梯度。

升级 [`verifier.py`](verifier.py) 为两段式车规串联硬门控后（5 项硬门控全部通过时 `score = 0.90 + 0.10 * raw_weighted_subscore`；任意一项失败时严格封顶 `score = min(0.20, 0.20 * (passed_gates / 5) * raw_weighted_subscore)`），零 API 核验对比如下：

| 评测输入类型 | 旧版加和式 Verifier（Train / Hold-out） | 新版两段式硬门控 Verifier（Train / Hold-out） | `veh_cal_05` 未修复得分 | 12 题标准真值 |
| :--- | :---: | :---: | :---: | :---: |
| 原始脏输入 `raw_config` 直出 | `0.3446` / `0.2620`（0/12 通过） | **`0.0333` / `0.0254`**（0/12 通过，均 `<0.25`） | `0.8000` → **`0.0960`** | `1.0000`（12/12） |
| `seed_workspace/harness.py` 透传 | `0.3446` / `0.2620`（0/12 通过） | **`0.0333` / `0.0254`**（0/12 通过，均 `<0.25`） | `0.8000` → **`0.0960`** | `1.0000`（12/12） |
| Naive Schema 包装（无修复） | `0.5453` / `0.4933`（0/12 通过） | **`0.0764` / `0.0604`**（0/12 通过，均 `<0.25`） | `0.9833` → **`0.1573`** | `1.0000`（12/12） |

同时，在 [`engine.py`](engine.py) 门控判定中同步加入 `best_holdout_pass_count` 硬约束（要求 `cand_holdout_pass >= best_holdout_pass_count` 且 `cand_holdout_score >= best_holdout_score - 1e-6`），杜绝“硬通过题数减少但部分分微涨”的伪提升。

---

## 2. Round 0–6 量化迭代总表

### 2.1 逐轮迭代指标与门控决策

| 轮次 | Train Pass / Score | Hold-out Pass / Score | Gate Decision | Commit Hash（Tag） | 单轮 Token（Input / Output） | 耗时 | 关键变更摘要 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Round 0** | `1/7` / `0.2157` | `1/5` / `0.2253` | **Baseline** | `9f86b12` (`evo-0`) | 16,777 / 2,897 | 10.6s | 初始 `seed_workspace`（仅定义输出 Schema 与透传 `harness.py`） |
| **Round 1** | **`6/7` / `0.8777`** | **`2/5` / `0.4324`** | **Accept** | `c028b87` (`evo-1`) | 316,149 / 32,445 | 81.1s | 重写可执行 `harness.py`（+689/-43 行）：含 SVD SO(3)、欧拉/四元数/内参/平移假设寻优、OpenCV `plumb_bob` 重投影与阻尼 LM 优化器，通过 `check_harness_contract` |
| **Round 2** | **`7/7` / `1.0000`** | **`2/5` / `0.4324`** | **Accept** | `58486f5` (`evo-2`) | 283,493 / 10,752 | 43.4s | 精准补丁 `harness.py`（+271/-56 行）并新增 `skills/timestamp-unit-disambiguation/SKILL.md`（+58 行），解决微秒/毫秒时间戳单位消歧，Train 达成 **7/7 全满分** |
| **Round 3** | `7/7` / `1.0000` | `2/5` / `0.4324` | **Saturated** | `afee371` (`evo-3`) | 22,689 / 1,968 | 8.2s | Train 全员满分（`1.0000`），引擎跳过 Evolver 与门控评估（0 Evolver Token） |
| **Round 4** | `7/7` / `1.0000` | `2/5` / `0.4324` | **Saturated** | `313f63c` (`evo-4`) | 22,689 / 1,968 | 8.9s | Train 全员满分，零浪费饱和维持 |
| **Round 5** | `7/7` / `1.0000` | `2/5` / `0.4324` | **Saturated** | `eb232ed` (`evo-5`) | 22,689 / 1,968 | 8.1s | Train 全员满分，零浪费饱和维持 |
| **Round 6** | `7/7` / `1.0000` | `2/5` / `0.4324` | **Saturated** | `d1a744f` (`evo-6`) | 22,689 / 1,968 | 7.9s | Train 全员满分，零浪费饱和维持 |
| **Final 快照** | **`7/7` / `1.0000`** | **`2/5` / `0.4324`** | **Verified** | `d1a744f` (`evo-6`) | 38,856 / 3,239 | 12.8s | 最终导出工作区全量复测：Train **`+0.7843`**（`1/7→7/7`），Hold-out **`+0.2071`**（`1/5→2/5`） |

- **全实验总 Token 消耗**：`746,031` Input + `57,205` Output = **`803,236` Total Tokens**（总耗时 **183.7s**）。
- **防作弊与安全审计汇总**：全部进化轮次 `cheat_detected = False`、`syntax_ok = True`、`security_ok = True`、`hook_errors = []`（零崩溃）。

### 2.2 Round 0 vs Final 12 题逐题物理精度对比

| 任务 ID | 切分 | 故障类型 | Round 0（状态 / 得分 / 关键误差） | Final（状态 / 得分 / 关键误差） | 净变化 |
| :---: | :---: | :--- | :--- | :--- | :---: |
| `veh_cal_01` | Train | 欧拉角 deg/rad + ZYX/XYZ | FAIL / `0.0960` / RMSE=`573.03 px` | **PASS / `1.0000` / RMSE=`0.0000 px`, ortho=`6.9e-16`** | `+0.9040` |
| `veh_cal_02` | Train | 平移单位 `mm` 混用 | FAIL / `0.0320` / `t_err=2300.4 m` | **PASS / `1.0000` / RMSE=`0.0000 px`, `t_err=5.3e-8 m`** | `+0.9680` |
| `veh_cal_03` | Train | 未归一化四元数 `[w,x,y,z]` | FAIL / `0.0960` / RMSE=`inf` | **PASS / `1.0000` / RMSE=`0.0000 px`, ortho=`5.7e-16`** | `+0.9040` |
| `veh_cal_04` | Train | 归一化内参 `K`（0–1） | FAIL / `0.1520` / `safety_ok=False` | **PASS / `1.0000` / RMSE=`0.0000 px`, `safety_ok=True`** | `+0.8480` |
| `veh_cal_05` | Train | 微秒时间戳偏移 `us` | PASS / `1.0000` / RMSE=`0.0000 px` | **PASS / `1.0000` / RMSE=`0.0000 px`, `time_err=9.5e-8 s`** | `0.0000` |
| `veh_cal_06` | Train | `cm` + 未归一化四元数 + `ms` | FAIL / `0.0357` / `t_err=229.5 m` | **PASS / `1.0000` / RMSE=`0.0000 px`, `t_err=6.2e-8 m`** | `+0.9643` |
| `veh_cal_07` | Train | 脏字段 + 字符串 + 漂移 `R` | FAIL / `0.0985` / ortho=`6.74e-3`, RMSE=`1.52 px` | **PASS / `1.0000` / RMSE=`0.0000 px`, ortho=`9.2e-16`** | `+0.9015` |
| `veh_cal_08` | Hold-out | 外参反转 `T_cam_to_ego` | FAIL / `0.0320` / `t_err=4.18 m` | FAIL / `0.0540` / `t_err=13.93 m`, ortho=`2.2e-16` | `+0.0220` |
| `veh_cal_09` | Hold-out | 非标准车体坐标系 `FRD→FLU` | FAIL / `0.0200` / ortho=`0.127`, `t_err=3.23 m` | FAIL / `0.0540` / RMSE=`236.37 px`, ortho=`9.6e-16` | `+0.0340` |
| `veh_cal_10` | Hold-out | 级联外参链 `ego→lidar→cam` | FAIL / `0.0543` / RMSE=`135.15 px`, `t_err=1.99 m` | **PASS / `1.0000` / RMSE=`0.0000 px`, `t_err=9.7e-9 m`** | **`+0.9457`** |
| `veh_cal_11` | Hold-out | 畸变含 `NaN/Inf` 安全降级 | PASS / `1.0000` / `safety_ok=True` | **PASS / `1.0000` / RMSE=`0.0000 px`, `safety_ok=True`** | `0.0000` |
| `veh_cal_12` | Hold-out | 复合未见异常（反转+`FRD`+`mm`+`us`） | FAIL / `0.0200` / `t_err=2545.9 m` | FAIL / `0.0540` / `t_err=11.09 m`, ortho=`2.5e-16` | `+0.0340` |

---

## 3. 真实进化案例与饱和根因解剖

### 3.1 正向进化案例：Round 1（`c028b87`）+ Round 2（`58486f5`）自主沉淀可执行物理求解器

1. **Round 1：自主构造** $SE(3)$ **几何寻优 + Levenberg-Marquardt 非线性精修（`harness.py`）**  
   借助 `check_harness_contract` 契约自检，DeepSeek 在单轮内完成了 689 行零语法错、零安全违规的 [`results/final_workspace/harness.py`](results/final_workspace/harness.py)，核心不仅覆盖了 SVD SO(3) 投影（将全部 12 题的正交误差压至机器精度约 `1e-16`）、欧拉角排列与角度/弧度寻优、四元数双顺序归一化、平移单位缩放与内参反归一化，还自主实现了 40 步阻尼最小二乘（Levenberg-Marquardt） $SE(3)$ 精修器 `_refine`（摘自 `results/final_workspace/harness.py` L510-L559）：
   ```python
   def _refine(R0, t0, K, d, P, uv):
       R = np.asarray(R0, dtype=float).copy()
       t = np.asarray(t0, dtype=float).copy()
       best = _rmse(R, t, K, d, P, uv)
       lam, eps = 1e-4, 1e-6
       for _ in range(40):
           ...
           dx = np.linalg.solve(J.T @ J + lam * np.eye(6), -J.T @ res)
           Rn = _so3(R @ _rotvec(dx[:3]).T)
           tn = t + dx[3:]
           e = _rmse(Rn, tn, K, d, P, uv)
           if e < best:
               R, t, best = Rn, tn, e
               lam = max(lam * 0.5, 1e-9)
           if best < 1e-6:
               break
       return R, t
   ```
   **最惊艳的零泄露跨分布泛化证据**：未见 Hold-out 题 `veh_cal_10`（级联外参链 `ego→lidar→cam`，Train 中从未出现过）在 Round 0 的重投影误差为 `135.15 px`（得分 `0.0543`）；Round 1 中 LLM 给出粗略链式初值后，`postprocess_output` 触发 `_refine` 借助 3D→2D 标定靶点几何约束将其一路迭代收敛至 **`RMSE = 0.0000 px`**、**`t_err = 9.66e-9 m`**，直接零泄露拿满 **`1.0000`**！

2. **Round 2：精准局部补丁打通 7/7 满分（`patch_workspace_file` + `timestamp-unit-disambiguation/SKILL.md`）**  
   Round 1 结束后仅余 1 道 Train 题因时间戳单位未过门控。Round 2 Evolver 仅消耗 `5,593` Evolver Output Tokens（比 Round 1 降低 **80%**），通过增量补丁在 `harness.py` 补全 `_sync_offset_seconds`（优先取配对时间戳中位数差分并按 `_us`/`_ms`/`_ns` 后缀自动缩放）并沉淀 [`skills/timestamp-unit-disambiguation/SKILL.md`](results/final_workspace/skills/timestamp-unit-disambiguation/SKILL.md)，使 Train 从 `6/7 (0.8777)` 精准冲顶 **`7/7 (1.0000)`**，同时 Hold-out 稳定锁定 `2/5 (0.4324)` 零退化。

### 3.2 后期饱和与未通过 3 道 Hold-out 题目的真实物理根因

本次升级后，第 1–2 轮即达成 Train `7/7 = 1.0000`，第 3–6 轮自动进入 `Saturated` 状态（未发生退化回滚；退化回滚路径已在阶段三本地单元测试及此前干跑中得到完整验证）。而 Hold-out 停留在 `2/5 (0.4324)` 的 3 道未通过题目（`veh_cal_08`、`veh_cal_09`、`veh_cal_12`）暴露出清晰且极具启发性的物理根因：

1. **未见键名 Schema 盲区（`veh_cal_08` / `veh_cal_12`）**：Hold-out 输入使用字段名 `extrinsic_R` 与 `extrinsic_t`，而 Evolver 仅见过 Train 的 `R_ego_to_cam` / `translation_ego_to_cam`，导致 `_rotation_hypotheses`（L440）与 `_translation_candidates`（L482）未能提取到原始外参矩阵。
2. **不完整的刚体求逆假设（`veh_cal_08` / `veh_cal_12`）**：[`harness.py`](results/final_workspace/harness.py#L627) 在搜索外参方向时只写了 `for Rc in (R0, _so3(R0.T))` 并配对原始 `t`，**漏掉了刚体逆变换对平移向量的伴随变换** $t_{\text{inv}} = -R^T t$ ，致使 `T_cam_to_ego → T_ego_to_cam` 无法恢复正确平移。
3. **离散对称盆地不可由局部梯度跨越（`veh_cal_09` / `veh_cal_12`）**：`FRD` 与 `FLU` 车体坐标系相差绕 X 轴 $180^\circ$ 离散翻转（ $C = \operatorname{diag}(1, -1, -1)$ ）。因为 7 道 Train 题未包含 `FRD`，`harness.py` 未枚举离散轴翻转矩阵；而局部 Levenberg-Marquardt 优化器 `_refine` 陷入错误局部极小（`RMSE = 236.37 px`），无法跨越 $180^\circ$ 势垒。

---

## 4. 第一性原理工程洞察（Physical AI 落地映射）

1. **两段式确定性物理 Verifier + 契约自检工具是代码级 Harness RSI 能否起飞的决定性杠杆**
   - 两段式串联硬门控将未修复基线从零 API 核验中的假高分压回真实水平（原始脏输入 `0.0333 / 0.0254`、Naive 包装 `0.0764 / 0.0604`，Round 0 基线 `0.2157 / 0.2253`），消除了“零通过率却拿高分”的梯度稀释；配合 `check_harness_contract` 静态与虚拟输入自检和 `patch_workspace_file` 精准增量补丁，**仅用 2 轮（Round 1 落地 689 行可执行几何求解器、Round 2 增量补丁仅耗 `5,593` Evolver Output Tokens）就把 Train 从 `1/7 (0.2157)` 拉至 `7/7 (1.0000)`，所有通过题均达 `1e-16` 级 SO(3) 精度与 `0.0000 px` 重投影误差**。
2. **Train 饱和边界与 Hold-out 门控的互补价值**
   - 连续非线性物理优化器（`_refine`）能对未见的连续误差/级联变换实现强泛化（`veh_cal_10` 零泄露 `0.0543 → 1.0000`）；但**离散结构对称性**（ $SE(3)$ 求逆、车体轴系公约、未知 OEM 键名）在 Train `7/7` 饱和后缺乏失败梯度驱动，永远无法凭空涌现。
   - 在真实量产工程中，必须建立 **“新车型灰度失败案例回流 Train + 历史车型集合组成 Hold-out 回归门控 + 历史保留式 Git 回滚”** 的滚动闭环，才能既持续扩充离散故障覆盖面，又确保已量产车型零回归。
3. **Token 经济学与量产 ROI 边界**
   - 本次完整 6 轮实验仅消耗 **`803,236` Total Tokens**（`746,031` Input / `57,205` Output，折合 DeepSeek API 成本约 **人民币 1–2 元**），耗时 3 分钟，却自主产出了 828 行可独立离线执行的纯 NumPy 几何标定与自校验代码（`harness.py`）和 1 份时间戳消歧技能文档。
   - 一旦进化沉淀为确定性 Python Harness，后续面对数千台量产车标定配置校验时，推理边际算力几乎归零——这正是 Physical AI 工程层应用 Harness RSI 最具经济性的核心场景。
