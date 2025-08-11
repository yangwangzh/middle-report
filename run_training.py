#!/usr/bin/env python3
"""
训练流程启动脚本
解决模块导入路径问题
"""

import sys
import os

# 添加src目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

# 设置环境变量
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 导入并运行训练流程
from examples.training_workflow_example import main, explain_training_flow
import asyncio

if __name__ == "__main__":
    print("🚀 启动中观分析报告训练流程...")
    explain_training_flow()
    print("\n" + "="*80)
    asyncio.run(main())
