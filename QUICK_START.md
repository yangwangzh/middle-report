# 快速开始指南

## 🚀 5分钟快速运行

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置API密钥
创建 `.env` 文件：
```env
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your_api_key_here
```

### 3. 准备数据文件
在项目根目录创建 `新建文件夹/` 并放入以下文件：
- `安徽广信农化股份有限公司.txt`
- `财务分析报告.txt`
- `行业分析报告.txt`
- `市场分析报告.txt`
- `农业政策报告.txt`
- `地区分析报告.txt`
- `上下游产业链分析报告.txt`
- `安徽广信农化股份有限公司中观报告.txt`

### 4. 运行示例
```bash
python examples/training_workflow_example.py
```

## 📊 预期输出

```
🎊 双重优化训练完成！
📊 最终结果：
   - 最佳分数：0.526
   - 总迭代轮次：3
   - 框架演进次数：4
   - 累计建议数：2
   - 总训练时间：45.2秒
```

## ⚠️ 注意事项

- 首次运行需要10-30分钟（MIPROv2优化）
- 确保有足够的API配额
- 需要稳定的网络连接

## 🆘 遇到问题？

查看详细指南：`USAGE_GUIDE.md`
