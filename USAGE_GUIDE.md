# 中观分析报告生成系统 - 使用指南

基于DSPy框架的智能投资分析报告生成系统，支持双重优化策略（DSPy评估建议 + MIPROv2优化指令）。

## 🚀 快速开始

### 1. 环境准备

#### 1.1 安装Python依赖
```bash
# 创建虚拟环境（推荐）
python -m venv wuyue
source wuyue/bin/activate  # Linux/Mac
# 或
wuyue\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

#### 1.2 配置环境变量
创建 `.env` 文件并配置LLM API密钥：

```bash
# 复制环境变量模板
cp env_example.txt .env
```

编辑 `.env` 文件：
```env
# LLM提供商选择 (deepseek, openai, qwen, claude)
LLM_PROVIDER=deepseek

# DeepSeek配置
DEEPSEEK_API_KEY=your_deepseek_api_key_here
DEEPSEEK_MODEL=deepseek-chat

# OpenAI配置（可选）
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-3.5-turbo

# 其他配置
LOG_LEVEL=INFO
```

### 2. 数据准备

#### 2.1 准备训练数据
在项目根目录创建数据文件夹：
```bash
mkdir -p "新建文件夹"
```

将以下文件放入 `新建文件夹/` 目录：
- `安徽广信农化股份有限公司.txt` - 公司基本信息
- `财务分析报告.txt` - 财务数据
- `行业分析报告.txt` - 行业分析
- `市场分析报告.txt` - 市场分析
- `农业政策报告.txt` - 政策分析
- `地区分析报告.txt` - 地区分析
- `上下游产业链分析报告.txt` - 产业链分析
- `安徽广信农化股份有限公司中观报告.txt` - 标准模板

#### 2.2 文件格式要求
- 所有文件使用UTF-8编码
- 文本格式，每行不超过1000字符
- 内容应包含相关的分析数据和见解

### 3. 运行训练示例

#### 3.1 基本运行
```bash
cd middle-report
python examples/training_workflow_example.py
```

#### 3.2 运行参数说明
系统会自动：
- 加载安徽广信农化的真实数据
- 执行双重优化训练流程
- 生成优化后的分析框架
- 输出训练结果和统计信息

### 4. 系统架构

#### 4.1 核心组件
```
src/
├── training_pipeline.py      # 训练管道（双重优化）
├── dspy_optimizer.py         # DSPy优化器
├── dspy_evaluator.py         # DSPy评估器
├── framework_enhancer.py     # 框架增强器
├── llm_clients.py           # LLM客户端
├── prompt_validator.py      # 提示词验证器
├── macro_analysis_generator.py  # 报告生成器
├── evaluator.py             # 传统评估器
└── quantum_parallel.py      # 量子并行处理器
```

#### 4.2 双重优化流程
1. **外层循环**：框架增强迭代
   - MIPROv2内层深度优化（27次试验）
   - DSPy评估建议提取
   - 框架增强器优化
   
2. **内层循环**：MIPROv2优化
   - Bootstrap few-shot示例生成
   - 指令优化
   - 贝叶斯优化参数搜索

### 5. 配置选项

#### 5.1 训练参数
在 `examples/training_workflow_example.py` 中可以调整：

```python
pipeline = DualOptimizationPipeline(
    max_iterations=3,           # 外层迭代次数
    convergence_threshold=0.85, # 收敛阈值
    batch_size=3,              # 批次大小
    use_dspy=True,             # 启用DSPy
    use_validation=True        # 启用验证
)
```

#### 5.2 优化策略
```python
optimizer = DSPyPromptOptimizer(
    llm_client=llm_client,
    optimization_strategy="mipro",  # 优化策略
    guideline_mode="variable_free"  # 指南模式
)
```

### 6. 输出结果

#### 6.1 训练统计
```
🎊 双重优化训练完成！
📊 最终结果：
   - 最佳分数：0.526
   - 总迭代轮次：3
   - 框架演进次数：4
   - 累计建议数：2
   - 总训练时间：45.2秒
```

#### 6.2 框架演进历史
```
🔧 分析框架演进历史:
  初始框架: 852 字符
  第1轮增强: 852 字符 (增强成功)
  第2轮增强: 852 字符 (增强成功)
  第3轮增强: 852 字符 (增强成功)
```

### 7. 故障排除

#### 7.1 常见问题

**问题1：API密钥错误**
```
❌ DeepSeek API Key未配置
```
**解决方案**：检查 `.env` 文件中的API密钥配置

**问题2：文件路径错误**
```
⚠️ 文件未找到: 安徽广信农化股份有限公司.txt
```
**解决方案**：确保数据文件在正确位置

**问题3：依赖包缺失**
```
ModuleNotFoundError: No module named 'dspy'
```
**解决方案**：重新安装依赖 `pip install -r requirements.txt`

#### 7.2 调试模式
启用详细日志：
```bash
export LOG_LEVEL=DEBUG
python examples/training_workflow_example.py
```

### 8. 高级功能

#### 8.1 自定义数据
修改 `examples/training_workflow_example.py` 中的 `load_real_data()` 函数来加载自定义数据。

#### 8.2 自定义评估
继承 `MacroAnalysisEvaluator` 类来实现自定义评估逻辑。

#### 8.3 自定义优化策略
修改 `DSPyPromptOptimizer` 的 `optimization_strategy` 参数：
- `"bootstrap"` - 基础优化
- `"random_search"` - 随机搜索
- `"mipro"` - MIPROv2优化
- `"combined"` - 组合优化

### 9. 性能优化

#### 9.1 并行处理
系统使用量子并行处理器加速数据处理：
```python
quantum_processor = QuantumParallelProcessor(
    max_samples=3,  # 并行样本数
    shots=50        # 量子比特数
)
```

#### 9.2 缓存优化
MIPROv2优化结果会自动缓存到 `examples/models/optimized_miprov2.json`。

### 10. 技术支持

如遇到问题，请检查：
1. Python版本 >= 3.8
2. 所有依赖包已正确安装
3. 环境变量配置正确
4. 数据文件格式正确

---

**注意**：首次运行可能需要较长时间，因为MIPROv2需要进行27次试验来找到最优参数组合。
