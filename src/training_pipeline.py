"""
自动化训练流程

实现端到端的写作纲领优化流程，整合量子并行处理、评估和优化。
"""

import numpy as np
import asyncio
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class AutomatedTrainingPipeline:
    """
    自动化训练流程
    实现端到端的写作纲领优化，整合量子并行处理、评估和优化。
    """
    def __init__(self, max_iterations: int = 100, convergence_threshold: float = 0.95,
                 batch_size: int = 16):
        """
        初始化自动化训练流程
        
        Args:
            max_iterations: 最大迭代次数
            convergence_threshold: 收敛阈值，达到此分数则提前停止
            batch_size: 每批处理的样本数量
        """
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.batch_size = batch_size
        self.training_history = []

    async def train(self, initial_prompt: str, training_data: List[Dict[str, Any]],
                   quantum_processor: Any, evaluator: Any, optimizer: Any, 
                   generator: Any) -> Dict[str, Any]:
        """
        执行自动化训练
        
        Args:
            initial_prompt: 初始提示词
            training_data: 训练数据
            quantum_processor: 量子并行处理器
            evaluator: 评估器
            optimizer: 提示词优化器
            generator: 报告生成器
        
        Returns:
            训练结果，包括最佳提示词和训练历史
        """
        logger.info("🚀 开始自动化训练流程")
        current_prompt = initial_prompt
        best_score = 0.0
        best_prompt = initial_prompt
        iteration = 0
        
        while iteration < self.max_iterations:
            logger.info(f"🔄 迭代 {iteration + 1}/{self.max_iterations}")
            
            # 量子并行处理训练数据
            processed_data = await quantum_processor.process_training_batch(training_data[:self.batch_size])
            
            # 执行优化迭代
            optimized_prompt, avg_score = await optimizer.optimize_iteration(
                current_prompt, processed_data, evaluator, generator
            )
            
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
                logger.info(f"✅ 新最佳分数: {best_score:.3f}")
            
            # 检查收敛
            if avg_score >= self.convergence_threshold:
                logger.info(f"🎉 达到收敛阈值 {avg_score:.3f} >= {self.convergence_threshold}, 提前停止训练")
                break
            
            current_prompt = optimized_prompt
            iteration += 1
        
        logger.info("🏁 训练完成")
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
