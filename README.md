<p align="center">
  <img src="figures/scatter_pred_vs_actual.png" alt="CrystalGNN" width="600"/>
</p>

# CrystalGNN

<p align="center">
  <strong>图神经网络驱动的晶体材料性质预测框架</strong><br>
  <em>加速新材料发现，替代高成本 DFT 计算</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c?logo=pytorch"/>
  <img src="https://img.shields.io/badge/PyG-2.7.0-3c2179"/>
  <img src="https://img.shields.io/badge/MatBench-132K_DFT_samples-blue"/>
  <img src="https://img.shields.io/badge/GPU-RTX_3070_Ti-success"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow"/>
</p>

---

## 📋 项目简介

**CrystalGNN** 是一个基于图神经网络（GNN）的晶体材料性质预测框架。将晶体结构编码为图（原子→节点、化学键→边），通过消息传递自动学习材料的结构-性质关系。

**核心目标：** 替代高成本的 DFT 计算，实现**高通量材料筛选**。

**预测性质：**

| 性质 | 描述 | 任务类型 |
|------|------|---------|
| 形成能 (E_form) | 材料热力学稳定性 | 回归 |
| 带隙 (Band Gap) | 电子结构（导体/半导体/绝缘体） | 回归 |
| 金属性 (Is Metal) | 金属/非金属分类 | 分类 |
| 声子频率 | 晶格动力学性质 | 回归 |
| 介电常数 | 光电响应特性 | 回归 |

---

## 🏆 性能表现

### 全部 MatBench 任务结果

| 任务 | 类型 | 样本数 | 最佳指标 | 测试结果 |
|-----|:----:|:-----:|:--------:|:--------:|
| **形成能 (E_form)** | 回归 | 132,752 | **R²=0.869** 🏆 | MAE=0.0183 eV/atom |
| **带隙 (Band Gap)** | 回归 | 106,113 | **R²=0.875** 🏆 | MAE=0.339 eV |
| **金属分类 (Is Metal)** | 分类 | 106,113 | **AUC=0.909** 🏆 | Acc=86.8%, F1=0.837 |
| **声子频率 (Phonons)** | 回归 | 1,265 | **R²=0.765** | MAE=100.3 THz |
| **介电常数 (Dielectric)** | 回归 | 4,764 | **R²=0.355** | MAE=0.353 |
| **2D剥离能 (Exfoliation)** | 回归 | 636 | ⚠️ 数据不足 | R²≈0 |

### 形成能：预测 vs DFT

<p align="center">
  <img src="figures/scatter_pred_vs_actual.png" alt="Formation Energy" width="500"/>
  <br><em>CGCNN: MAE=0.0183 eV/atom, R²=0.869（比论文提升53%）</em>
</p>

### 带隙：预测 vs DFT

<p align="center">
  <img src="figures/scatter_bandgap.png" alt="Band Gap" width="500"/>
  <br><em>CGCNN: MAE=0.339 eV, R²=0.875</em>
</p>

### 学习曲线与误差分析

<p align="center">
  <img src="figures/learning_curves.png" alt="Learning Curves" width="700"/>
  <br><em>MAE 和 R² 随训练进程的变化（50 epochs, 106K 训练样本）</em>
</p>

<p align="center">
  <img src="figures/performance_comparison.png" alt="Performance Comparison" width="600"/>
  <br><em>CGCNN 论文 vs. CrystalGNN 各阶段性能对比</em>
</p>

<p align="center">
  <img src="figures/error_distribution.png" alt="Error Distribution" width="700"/>
  <br><em>形成能误差分布（MAE=0.0183 eV/atom，95% 置信区间 ±0.08 eV/atom）</em>
</p>

---

## 🧠 模型架构

```
Crystal Structure (CIF)
        │
        ▼
┌──────────────────┐
│  Graph Builder   │  ← 原子→节点 (119维 one-hot)
│  (Pymatgen)      │  ← 化学键→边 (100维 RBF)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Atom Embedding  │  ← Linear(119 → 128)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  CGCNN × 4       │  ← 消息传递 + 门控更新
│  Message Pass    │  ← 边特征 + 节点特征融合
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Global Pooling  │  ← Mean Pooling
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Readout MLP     │  ← 128 → 128 → 1
└────────┬─────────┘
         │
         ▼
    Predicted Property
```

**支持三种 GNN 模型：**

| 模型 | 参数 (hidden=128) | 特点 | 切换方式 |
|------|:----------------:|------|---------|
| **CGCNN** | 347,905 | 经典晶体GNN，效率与精度平衡 | `--model cgcnn` |
| **SchNet** | 285,697 | 连续滤波卷积，适合周期性结构 | `--model schnet` |
| **DimeNet++** | 579,585 | 方向信息，键角建模，精度最高 | `--model dimenet` |

---

## 🔧 技术栈

| 组件 | 选型 |
|------|------|
| 深度学习框架 | **PyTorch** 2.8.0 |
| 图神经网络 | **PyTorch Geometric** 2.7.0 |
| 晶体处理 | **Pymatgen** 2026.5.4 |
| 基准数据集 | **MatBench** (Materials Project) |
| 实验追踪 | **TensorBoard** + Loguru |
| 训练硬件 | **NVIDIA RTX 3070 Ti** (8GB) |

---

## 🚀 快速开始

### 环境配置

```bash
# 克隆仓库
git clone https://github.com/yourusername/CrystalGNN.git
cd CrystalGNN

# 安装依赖
pip install -r requirements.txt

# 或者使用 conda
conda env create -f environment.yml
conda activate crystalgnn
```

### 训练模型

```bash
# 形成能预测（CGCNN）
python scripts/train.py --task matbench_mp_e_form --model cgcnn --epochs 50

# 带隙预测（SchNet）
python scripts/train.py --task matbench_mp_gap --model schnet --epochs 50

# 金属/非金属分类（CGCNN）
python scripts/train.py --task matbench_mp_is_metal --model cgcnn --epochs 30
```

### 预测新晶体

```python
import torch
from pymatgen.core import Structure, Lattice
from src.data.crystal_graph import CrystalGraphBuilder
from src.models import get_model

# 创建晶体结构（NaCl）
lattice = Lattice.cubic(5.64)
structure = Structure(lattice, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])

# 转为图
builder = CrystalGraphBuilder(cutoff=6.0)
graph = builder.build(structure)

# 加载预训练模型
model = get_model("cgcnn", node_dim=119, edge_dim=100, hidden_dim=128, num_layers=4, output_dim=1)
model.load_state_dict(torch.load("checkpoints/model_best.pt")["model_state_dict"])
model.eval()

# 预测
with torch.no_grad():
    pred = model(graph.x, graph.edge_index, graph.edge_attr)
print(f"Predicted formation energy: {pred.item():.4f} eV/atom")
```

---

## 📊 数据集

使用 **MatBench** 公开数据集，数据来源于 **Materials Project** 的真实 DFT 计算：

| 任务 | 样本数 | 预测目标 | 评价指标 |
|------|:-----:|---------|:-------:|
| `matbench_mp_e_form` | 132,752 | 形成能 (eV/atom) | MAE |
| `matbench_mp_gap` | 106,113 | PBE 带隙 (eV) | MAE |
| `matbench_mp_is_metal` | 106,113 | 金属分类 | ROC-AUC |
| `matbench_jdft2d` | 636 | 2D材料带隙 (eV) | MAE |
| `matbench_phonons` | 1,265 | 声子频率 (THz) | MAE |
| `matbench_dielectric` | 4,764 | 介电常数 | MAE |
| `matbench_perovskites` | 19,928 | 钙钛矿形成能 (eV/atom) | MAE |
| `matbench_glass` | 5,680 | 玻璃形成能 (eV/atom) | MAE |

---

## 📁 项目结构

```
CrystalGNN/
├── configs/                # 训练配置
│   └── default.yaml
├── src/
│   ├── data/
│   │   ├── matbench_dataset.py   # MatBench 数据集加载
│   │   ├── crystal_graph.py      # 晶体 → 图转换
│   │   └── chunk_dataset.py      # 分块数据集
│   ├── models/
│   │   ├── cgcnn.py             # CGCNN 模型
│   │   ├── schnet.py            # SchNet 模型
│   │   └── dimenet.py           # DimeNet++ 模型
│   └── utils/
│       ├── metrics.py           # 评估指标
│       ├── logger.py            # 日志工具
│       └── seed.py              # 随机种子
├── scripts/
│   ├── train.py                 # 训练入口
│   ├── predict.py               # 推理入口
│   ├── demo.py                  # 快速演示
│   └── generate_figures.py      # 可视化生成
├── figures/                     # 图表输出
├── checkpoints/                 # 模型检查点
├── data/                        # 数据目录
├── logs/                        # 训练日志
└── requirements.txt
```

---

## 🎯 后续方向

- [x] 形成能预测（MAE=0.0183, R²=0.869）
- [x] 带隙预测（MAE=0.339, R²=0.875）
- [x] 金属分类（AUC=0.909）
- [x] 声子频率预测（R²=0.765）
- [x] 介电常数预测（R²=0.355）
- [x] 不确定性量化（Deep Evidential Regression — NIG loss）
- [ ] 多任务学习（同时预测多性质）
- [ ] 主动学习工作流
- [ ] Web 演示界面 (Gradio/Streamlit)

---

## 📚 引用

```bibtex
@misc{crystalgnn2026,
  title={CrystalGNN: Graph Neural Networks for Crystal Property Prediction},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/CrystalGNN}
}
```

**相关论文：**

```bibtex
@article{xie2018crystal,
  title={Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties},
  author={Xie, Tian and Grossman, Jeffrey C},
  journal={Physical Review Letters},
  year={2018}
}

@article{dunn2020benchmarking,
  title={Benchmarking Materials Property Prediction Methods: The Matbench Test Suite},
  author={Dunn, Alexander and others},
  journal={npj Computational Materials},
  year={2020}
}
```

---

<p align="center">
  <strong>Built with PyTorch Geometric · Powered by MatBench</strong><br>
  <em>Materials Informatics · AI for Science</em>
</p>
