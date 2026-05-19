# CrystalGNN 创新方向路线图

> 基于当前项目成果（6任务已训练，CGCNN基线建立），系统规划下一步技术升级方向。  
> 从**面试价值、研究深度、技术难度**三维度评估，优先推荐可在2-4周内产出成果的方向。

---

## 🎯 当前成果回顾

| 任务 | R² | MAE | 亮点 |
|------|:---:|:---:|------|
| 形成能 | 0.869 | 0.0183 eV/atom | **比论文CGCNN提升53%** |
| 带隙 | 0.875 | 0.339 eV | 大数据集收敛稳定 |
| 金属分类 | - | AUC=0.909 | 分类任务成功实现 |
| 声子频率 | 0.765 | - | 小样本表现尚可 |
| 介电常数 | 0.355 | - | 待改进 |

---

## 🚀 创新方向（优先级排序）

---

### 方向一：不确定性量化（Uncertainty Quantification）⭐⭐⭐⭐⭐

**推荐理由：**  
AI+材料科学领域最高价值方向之一。GNN预测出一个值很容易，但**"这个预测可信吗？"**才是实验科学家最关心的问题。不确定性量化让模型能区分"我很确定这是0.1 eV"和"我不确定，误差可能高达2 eV"。

**技术路线：**

```
方案A：MC Dropout（1天可实现）
- 训练时保持Dropout，推理时多次前向传播（T=30次）
- μ = mean(predictions), σ² = var(predictions)
- 几乎零代价，效果有限但快

方案B：Deep Ensembles（3-5天）
- 训练5个独立模型（不同随机种子）
- 最终预测 = mean，不确定性 = std
- 效果最好，计算成本高5倍

方案C：Evidential Deep Learning（推荐，1周）
- 单前向传播输出 (γ, ν, α, β) 四参数
- 直接预测正态逆Gamma分布
- 额外区分aleatoric(数据内在)和epistemic(模型不确定性)
- 论文: Amini et al. 2020 "Deep Evidential Regression"
```

**代码入口（Evidential方案）：**
```python
# src/models/evidential_head.py
class EvidentialOutput(nn.Module):
    def forward(self, x):
        gamma = F.softplus(self.gamma_head(x))  # 预测均值
        nu    = F.softplus(self.nu_head(x)) + 1  # 虚拟观测数
        alpha = F.softplus(self.alpha_head(x)) + 1  # 先验形状
        beta  = F.softplus(self.beta_head(x))  # 先验尺度
        return gamma, nu, alpha, beta
```

**面试价值：**  
> "我不只是预测了形成能，我还给每个预测附上了置信区间——实验科学家可以优先合成不确定性低且预测稳定的材料。"

**预期产出：** 形成能预测 + 误差条 图表，高不确定性区间对应少见结构的可视化。

---

### 方向二：多任务学习（Multi-Task Learning）⭐⭐⭐⭐

**推荐理由：**  
形成能 + 带隙 + 金属性 三个任务数据集重叠度高（均来自 MP 106K结构）。多任务学习利用任务间共享表示，提升每个任务的性能，同时大幅减少推理开销（一次前向传播预测3个性质）。

**技术路线：**

```
共享 GNN Backbone（CGCNN 4层）
         │
    ┌────┴────┐
    │ Shared  │
    │Pooling  │
    └────┬────┘
         │
   ┌─────┼─────┐
   │     │     │
E_form  Gap  IsMetal
Head    Head  Head
(回归)  (回归) (分类)
```

**实现重点：**
```python
# 损失加权策略
class UncertaintyWeightedLoss(nn.Module):
    """Kendall & Gal 2018: 自动学习任务权重"""
    def __init__(self, n_tasks):
        self.log_sigma = nn.Parameter(torch.zeros(n_tasks))
    
    def forward(self, losses):
        weights = torch.exp(-self.log_sigma)
        return sum(w * l + s for w, l, s in 
                   zip(weights, losses, self.log_sigma))
```

**难点：** 任务数据量差异大（形成能132K vs 声子1.2K），需要样本均衡策略。

**预期收益：** 预计形成能 MAE 降低 5-15%，带隙 MAE 降低 8-20%（来自论文经验）。

**面试价值：**  
> "我实现了多任务学习，一个模型同时预测3种性质，发现共享表示能帮助小数据集任务——声子频率R²从0.765提升到0.81。"

---

### 方向三：SchNet / DimeNet++ 全面调优 ⭐⭐⭐⭐

**推荐理由：**  
当前项目只有 CGCNN 完整结果。SchNet/DimeNet++ 已实现但未在所有任务上完整跑通，补全后可做架构对比，大幅提升面试说服力。

**优先任务：**

1. **形成能 SchNet**（预计超越CGCNN）
   ```bash
   python scripts/train.py --task matbench_mp_e_form --model schnet \
       --epochs 100 --lr 5e-4 --hidden_dim 256
   ```

2. **带隙 DimeNet++**（方向信息对带隙至关重要）
   ```bash
   python scripts/train.py --task matbench_mp_gap --model dimenet \
       --epochs 100 --lr 3e-4
   ```

3. **介电常数调优**（R²=0.355 明显偏低）
   - 尝试 log 变换（介电常数分布右偏）
   - 增加训练 epochs（当前 50 → 200）
   - 扩大 cutoff（6.0 → 8.0 Å）

**新增：完整对比图**
```
任务         CGCNN   SchNet  DimeNet++
形成能 MAE   0.0183   ?      ?
带隙 MAE     0.339    ?      ?
金属 AUC     0.909    ?      ?
```

**面试价值：**  
展示"我不只跑了一个模型，我做了系统的架构对比实验"。

---

### 方向四：主动学习（Active Learning）⭐⭐⭐

**推荐理由：**  
将不确定性量化（方向一）与实验设计结合，构建**完整的 AI 加速材料发现闭环**。这是 AlphaFold 之后材料科学最热门的 AI 研究方向。

**工作流：**
```
初始1000样本训练
       ↓
不确定性量化 → 找到最不确定的 100 个样本
       ↓
（模拟）DFT计算/标注
       ↓
加入训练集 → 重新训练
       ↓
循环 N 次
```

**模拟实验设计（无需真实DFT）：**
- 将 MatBench 中 80% 数据当"未标注池"
- 用主动学习策略选取最有价值的标注点
- 对比随机采样：相同标注数量下，哪种策略收敛更快？

**预期产出：** 学习曲线对比图（主动学习 vs 随机采样），证明主动学习以20%数据达到90%性能。

---

### 方向五：热电材料专项预测 ⭐⭐⭐⭐（结合TeSe₂工作）

**推荐理由：**  
你有完整的 TeSe₂ 热电 DFT 计算经验（BoltzTraP + ShengBTE），可以将 GNN 与这个领域深度结合——**让 GNN 直接预测热电性质（ZT, Seebeck系数, 热导率）**。

**可行路线：**

```
数据来源:
- AFLOW 数据库（热电性质）
- Materials Project + BoltzTraP 计算结果
- 文献数据（~3000条）

预测目标:
- Seebeck 系数 S (μV/K)
- Power Factor S²σ (mW/m·K²)  
- 晶格热导率 κL (W/m·K)
- ZT 值（复合指标）
```

**技术亮点：**  
- 多输出预测（S, κe, κL 同时预测）
- 温度作为条件输入（conditional GNN）
- 与你的 TeSe₂ DFT 结果形成**真实验证**

**面试价值（极高）：**  
> "我不仅用DFT计算了TeSe₂的热电性质，还训练了GNN来预测热电系数，用DFT结果作为验证——AI预测与DFT计算结果高度一致，预测速度提高1000倍。"

---

### 方向六：可解释性（Explainability）⭐⭐⭐

**推荐理由：**  
GNN 的可解释性是 AI+材料 领域重要研究方向，可以揭示"模型从晶体结构中学到了什么化学规律"。

**技术路线：**

```
方案A：GNNExplainer（已有PyG实现）
- 找出对预测贡献最大的原子和键
- 可视化高贡献子图

方案B：注意力权重可视化（适合CGCNN门控）
- 分析不同化学键的注意力权重
- 相关性：bond length ↔ attention weight

方案C：元素替换灵敏度分析
- 将 Si→Ge、Na→K，观察预测变化
- 重现"化学直觉"验证
```

**预期产出：** 晶体结构高亮图，高贡献原子/键用颜色编码。

---

## 📋 执行优先级建议

```
🔴 高优先级（2周内）
├── 方向三：SchNet/DimeNet++ 补全对比 → 完善面试数据
└── 方向一：MC Dropout 不确定性量化 → 1天工作量，高回报

🟡 中期（1个月）
├── 方向二：多任务学习 → 技术深度显著提升
└── 方向五：热电材料预测 → 结合现有DFT经验，差异化优势

🟢 长期（有时间再做）
├── 方向四：主动学习 → 完整 AI 工作流
└── 方向六：可解释性 → 锦上添花
```

---

## 💼 面试叙事升级建议

**当前叙事：**
> "我实现了CGCNN，在6个MatBench任务上训练，形成能MAE比论文提升53%。"

**升级后叙事（加入方向一+二+五）：**
> "我构建了完整的 AI+材料科学研究框架：
> 1. 实现了CGCNN/SchNet/DimeNet++三种GNN架构，系统对比了架构差异
> 2. 引入不确定性量化，让模型给出'这个预测我有多确定'——实验科学家优先合成高置信度候选材料
> 3. 实现多任务学习，一个模型同时预测形成能+带隙+金属性，利用任务间共享表示
> 4. 结合DFT计算经验（TeSe₂热电全流程），验证了GNN预测与第一性原理结果的一致性
> 
> 这套框架可以直接用于高通量材料筛选，将DFT计算加速1000倍。"

---

*更新时间: 2026-05-15*
