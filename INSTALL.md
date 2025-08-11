# 安装指南

## 系统要求

- Python >= 3.8
- 推荐使用虚拟环境

## 安装方式

### 1. 核心功能安装（最小依赖）

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装核心依赖
pip install -r requirements-core.txt
```

### 2. 完整功能安装

```bash
# 安装完整依赖（包含评估、可视化等功能）
pip install -r requirements.txt
```

### 3. 开发环境安装

```bash
# 安装开发依赖（包含测试、代码质量工具等）
pip install -r requirements-dev.txt
```

## 依赖说明

### 核心依赖
- **numpy**: 数值计算
- **scikit-learn**: 机器学习（PCA降维）
- **sentence-transformers**: 文本嵌入
- **pyyaml**: 配置文件解析
- **wuyue**: 量子计算框架
- **wuyue_machine_learning**: 量子机器学习

### 可选依赖
- **pandas**: 数据处理和分析
- **matplotlib/seaborn**: 结果可视化
- **nltk/spacy**: 高级文本处理
- **rouge-score/bert-score**: 文本评估指标
- **aiohttp**: 网络请求
- **loguru**: 增强日志功能

## 验证安装

```bash
# 运行测试
python -m pytest tests/

# 或运行简单验证
python -c "from src import QuantumParallelProcessor; print('安装成功！')"
```

## 常见问题

### 1. 量子框架安装失败
确保安装了正确版本的 wuyue 框架：
```bash
pip install wuyue>=0.5.0 wuyue_machine_learning>=1.0.9
```

### 2. PyTorch 安装问题
sentence-transformers 会自动安装 PyTorch，如需特定版本：
```bash
pip install torch>=1.12.0 --index-url https://download.pytorch.org/whl/cpu
```

### 3. 内存不足
对于大模型，建议至少 8GB RAM，可通过以下方式优化：
```python
# 使用较小的嵌入模型
evaluator = MacroAnalysisEvaluator("sentence-transformers/all-MiniLM-L6-v2")
```
