"""
中观分析报告生成系统

一个基于量子并行处理和提示词优化的中观分析报告生成系统。
"""

__version__ = "1.0.0"
__author__ = "五岳编程框架团队"

from .prompt_optimizer import PromptOptimizer
from .quantum_parallel import QuantumParallelProcessor
from .evaluator import MacroAnalysisEvaluator
from .training_pipeline import AutomatedTrainingPipeline
from .template_manager import TemplateManager
from .macro_analysis_generator import MacroAnalysisGenerator

__all__ = [
    "PromptOptimizer",
    "QuantumParallelProcessor", 
    "MacroAnalysisEvaluator",
    "AutomatedTrainingPipeline",
    "TemplateManager",
    "MacroAnalysisGenerator"
]
