"""
中观分析报告生成系统测试模块

包含所有测试用例，用于验证系统各个组件的功能和完整工作流程。
"""

__version__ = "1.0.0"
__author__ = "五岳编程框架团队"

# 导入所有测试模块
from . import test_data_loader
from . import test_macro_analysis_generator
from . import test_quantum_parallel
from . import test_evaluator
from . import test_integration

__all__ = [
    "test_data_loader",
    "test_macro_analysis_generator", 
    "test_quantum_parallel",
    "test_evaluator",
    "test_integration"
]
