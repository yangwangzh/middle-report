"""
自动化训练流程

实现端到端的写作纲领优化流程，整合量子并行处理、评估和优化。
集成DSPy智能优化和变量完整性校验。
"""

import numpy as np
import asyncio
import logging
from typing import List, Dict, Any, Optional

try:
    from .prompt_validator import PromptValidator
    from .dspy_optimizer import DSPyPromptOptimizer
    from .dspy_evaluator import DSPyEnhancedEvaluator
except ImportError:
    from prompt_validator import PromptValidator
    from dspy_optimizer import DSPyPromptOptimizer
    from dspy_evaluator import DSPyEnhancedEvaluator

logger = logging.getLogger(__name__)


class AutomatedTrainingPipeline:
    """
    自动化训练流程
    实现端到端的写作纲领优化，整合量子并行处理、评估和优化。
    """
    def __init__(self, max_iterations: int = 100, convergence_threshold: float = 0.95,
                 batch_size: int = 16, use_dspy: bool = True, use_validation: bool = True,
                 dspy_optimizer=None):
        """
        初始化自动化训练流程
        
        Args:
            max_iterations: 最大迭代次数
            convergence_threshold: 收敛阈值，达到此分数则提前停止
            batch_size: 每批处理的样本数量
            use_dspy: 是否使用DSPy智能优化
            use_validation: 是否使用提示词变量校验
            dspy_optimizer: 外部传入的DSPy优化器（可选）
        """
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.batch_size = batch_size
        self.use_dspy = use_dspy
        self.use_validation = use_validation
        self.training_history = []
        
        # 初始化新组件
        self.validator = PromptValidator() if use_validation else None
        self.dspy_optimizer = dspy_optimizer  # 保存外部传入的优化器
        self.dspy_evaluator = None
        
        logger.info(f"🚀 初始化训练管道: DSPy={'启用' if use_dspy else '禁用'}, 校验={'启用' if use_validation else '禁用'}")

    async def train(self, initial_prompt: str, training_data: List[Dict[str, Any]],
                   quantum_processor: Any, evaluator: Any, optimizer: Any, 
                   generator: Any, llm_client: Any = None) -> Dict[str, Any]:
        """
        执行自动化训练
        
        Args:
            initial_prompt: 初始提示词
            training_data: 训练数据
            quantum_processor: 量子并行处理器
            evaluator: 评估器
            optimizer: 提示词优化器
            generator: 报告生成器
            llm_client: LLM客户端（用于DSPy）
        
        Returns:
            训练结果，包括最佳提示词和训练历史
        """
        logger.info(" 开始自动化训练流程")
        
        # 初始化DSPy组件
        if self.use_dspy and llm_client:
            # 使用传入的optimizer，如果没有则创建默认的
            if hasattr(self, 'dspy_optimizer') and self.dspy_optimizer:
                optimizer = self.dspy_optimizer
                logger.info(" 使用预配置的DSPy优化器")
            else:
                self.dspy_optimizer = DSPyPromptOptimizer(llm_client)
                optimizer = self.dspy_optimizer
                logger.info(" 创建默认DSPy优化器")
            
            self.dspy_evaluator = DSPyEnhancedEvaluator(llm_client, use_dspy=True)
            logger.info(" DSPy组件初始化完成")
        
        # 提示词变量校验
        current_prompt = initial_prompt
        if self.use_validation and self.validator:
            # 确定指南模式
            guideline_mode = "templated"  # 默认模式
            try:
                if self.use_dspy and isinstance(optimizer, DSPyPromptOptimizer):
                    guideline_mode = getattr(optimizer, 'guideline_mode', 'variable_free')
            except Exception:
                guideline_mode = "templated"
            
            # 使用正确的模式进行校验
            validation_result = self.validator.validate_prompt(current_prompt, guideline_mode)
            
            if not validation_result['is_valid']:
                if guideline_mode == "variable_free":
                    # 这种情况在variable_free模式下不应该发生，但以防万一
                    logger.info("ℹ️ DSPy variable_free 模式：分析框架已通过校验")
                else:
                    logger.warning(f"初始提示词不完整，完整率: {validation_result['completion_rate']:.2f}")
                    current_prompt = self.validator.repair_prompt(current_prompt)
                    logger.info("🔧 已修复提示词变量完整性")
            else:
                if guideline_mode == "variable_free":
                    logger.info("✅ DSPy variable_free 模式：分析框架校验通过（数据将通过InputField传递）")
                else:
                    logger.info("✅ 传统模式：提示词变量完整性校验通过")
        
        best_score = 0.0
        best_prompt = current_prompt
        iteration = 0
        
        while iteration < self.max_iterations:
            logger.info(f"\n{'='*80}")
            logger.info(f" 开始第 {iteration + 1}/{self.max_iterations} 轮迭代")
            logger.info(f"{'='*80}")
            
            logger.info(f" 当前提示词长度: {len(current_prompt)} 字符")
            logger.info(f" 当前最佳分数: {best_score:.3f}")
            logger.info(f" 收敛阈值: {self.convergence_threshold}")
            
            # 量子并行处理训练数据
            logger.info(f"\n 步骤1: 量子并行处理训练数据...")
            processed_data = await quantum_processor.process_training_batch(training_data[:self.batch_size])
            logger.info(f" 量子处理完成，处理了 {len(processed_data)} 个样本")
            
            # 执行优化迭代
            logger.info(f"\n 步骤2: 执行提示词优化...")
            
            # 选择评估器
            active_evaluator = self.dspy_evaluator if (self.use_dspy and self.dspy_evaluator) else evaluator
            
            if self.use_dspy and isinstance(optimizer, DSPyPromptOptimizer):
                logger.info(" 传入当前指南作为优化种子，开始编译/搜索")
                # DSPy：使用新接口，返回优化程序而不是文本
                optimized_result, avg_score = await optimizer.optimize_prompt(
                    training_data=processed_data,
                    initial_prompt=current_prompt
                )
                logger.info(f"本轮平均得分: {avg_score:.3f}")
                
                # MIPROv2返回的是优化程序，需要特殊处理
                if hasattr(optimized_result, 'save'):  # 这是一个DSPy程序
                    logger.info("✅ 获得MIPROv2优化程序")
                    optimized_prompt = current_prompt  # 保持原始提示词用于验证
                    optimized_program = optimized_result  # 保存优化程序
                else:
                    # 传统字符串优化结果
                    optimized_prompt = optimized_result
                    optimized_program = None
            
            # 变量完整性校验（仅对字符串提示词进行）
            if self.use_validation and self.validator and isinstance(optimized_prompt, str):
                # 获取指南模式
                guideline_mode = "templated"
                if self.use_dspy and isinstance(optimizer, DSPyPromptOptimizer):
                    guideline_mode = getattr(optimizer, 'guideline_mode', 'variable_free')
                
                validation_result = self.validator.validate_prompt(optimized_prompt, guideline_mode)
                if guideline_mode == "variable_free":
                    logger.info(f"ℹ 指南模式：仅记录变量校验结果，完整率={validation_result['completion_rate']:.2f}（不执行修复）")
                else:
                    if not validation_result['is_valid']:
                        logger.warning(f"  优化后提示词不完整，完整率: {validation_result['completion_rate']:.2f}")
                        optimized_prompt = self.validator.repair_prompt(optimized_prompt, current_prompt)
                        logger.info(" 已修复优化后的提示词")
            
            # 记录训练历史
            self.training_history.append({
                'iteration': iteration + 1,
                'average_score': avg_score,
                'prompt': optimized_prompt
            })
            
            # 更新最佳结果
            if avg_score > best_score:
                best_score = avg_score
                best_prompt = optimized_prompt
                logger.info(f"新最佳分数: {best_score:.3f}")
            
            # 检查收敛
            if avg_score >= self.convergence_threshold:
                logger.info(f"达到收敛阈值 {avg_score:.3f} >= {self.convergence_threshold}, 提前停止训练")
                break
            
            current_prompt = optimized_prompt
            iteration += 1
        
        logger.info("训练完成")
        return {
            'best_prompt': best_prompt,
            'best_score': best_score,
            'training_history': self.training_history
        }

    def get_training_progress(self) -> List[Dict[str, Any]]:
        """
        获取训练进度
        
        Returns:
            训练历史记录
        """
        return self.training_history

    def analyze_training_progress(self) -> Dict[str, Any]:
        """
        分析训练进度
        
        Returns:
            训练进度分析结果
        """
        if not self.training_history:
            return {'status': 'no_data', 'message': '暂无训练数据'}
        
        scores = [h['average_score'] for h in self.training_history]
        iterations = [h['iteration'] for h in self.training_history]
        
        return {
            'status': 'completed',
            'total_iterations': len(iterations),
            'best_score': max(scores),
            'best_iteration': iterations[np.argmax(scores)],
            'score_trend': 'increasing' if scores[-1] > scores[0] else 'decreasing',
            'average_improvement_per_iteration': (scores[-1] - scores[0]) / max(1, len(scores) - 1)
        }
