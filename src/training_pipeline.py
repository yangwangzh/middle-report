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


class DualOptimizationPipeline(AutomatedTrainingPipeline):
    """
    双重优化管道：结合DSPy评估建议和MIPROv2优化指令
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.suggestion_history = []  # 记录建议历史
        self.framework_evolution = []  # 记录框架演进历史
        self.mipro_instruction_history = []  # 记录MIPROv2指令历史
        
    async def train(self, initial_prompt: str, training_data: List[Dict[str, Any]],
                   quantum_processor: Any, evaluator: Any, optimizer: Any, 
                   generator: Any, llm_client: Any = None) -> Dict[str, Any]:
        """
        执行双重优化训练流程
        """
        logger.info("🚨🚨🚨 进入DualOptimizationPipeline.train方法 🚨🚨🚨")
        logger.info("🔄 开始双重优化训练流程（DSPy评估建议 + MIPROv2优化指令）")
        
        # 初始化DSPy组件
        if self.use_dspy and llm_client:
            if hasattr(self, 'dspy_optimizer') and self.dspy_optimizer:
                optimizer = self.dspy_optimizer
                logger.info("✅ 使用预配置的DSPy优化器")
            else:
                self.dspy_optimizer = DSPyPromptOptimizer(llm_client)
                optimizer = self.dspy_optimizer
                logger.info("✅ 创建默认DSPy优化器")
            
            self.dspy_evaluator = DSPyEnhancedEvaluator(llm_client, use_dspy=True)
            logger.info("✅ DSPy组件初始化完成")
        
        import time
        training_start_time = time.time()
        
        # 🔍 添加调试日志
        logger.info(f"🔍 调试：max_iterations={self.max_iterations}, convergence_threshold={self.convergence_threshold}")
        logger.info(f"🔍 调试：训练数据数量={len(training_data)}")
        
        current_framework = initial_prompt  # 当前分析框架
        best_score = 0.0
        best_framework = initial_prompt
        best_program = None
        
        # 记录初始框架
        self.framework_evolution.append({
            'iteration': 0,
            'framework': current_framework,
            'length': len(current_framework),
            'source': 'initial'
        })
        
        logger.info(f"🔍 调试：准备开始迭代循环，max_iterations={self.max_iterations}")
        
        for iteration in range(self.max_iterations):
            import time
            iteration_start_time = time.time()
            
            # 🔍 添加调试日志
            logger.info(f"🔍 调试：当前迭代 {iteration+1}/{self.max_iterations}")
            logger.info(f"🔍 调试：是否需要框架增强：{iteration < self.max_iterations - 1}")
            
            logger.info(f"\n🔄 外层第{iteration+1}/{self.max_iterations}轮优化开始")
            if iteration > 0:
                logger.info(f"📈 当前最佳分数：{best_score:.3f}")
            
            # 量子并行处理训练数据
            logger.info("🔍 调试：开始量子并行处理...")
            processed_data = await quantum_processor.process_training_batch(training_data[:self.batch_size])
            logger.info(f"🔍 调试：量子处理完成，处理了{len(processed_data)}个样本")
            
            # MIPROv2内层深度优化 (包含内层循环次数)
            logger.info("🔍 调试：开始MIPROv2优化...")
            optimized_program, score = await optimizer.optimize_prompt(
                training_data=processed_data,
                initial_prompt=current_framework  # 🔑 关键：将当前框架作为种子
            )
            logger.info(f"🔍 调试：MIPROv2优化完成，得分：{score:.3f}")
            
            logger.info(f"✅ 外层第{iteration+1}轮完成，得分：{score:.3f}")
            
            # ================================
            # 步骤3：使用框架增强器进行优化（如果不是最后一轮）
            # ================================
            if iteration < self.max_iterations - 1:  # 最后一轮不需要框架增强
                logger.info(f"\n🔧 步骤3: 框架增强优化...")
                logger.info(f"🔍 调试：进入框架增强分支，iteration={iteration}, max_iterations={self.max_iterations}")
                
                try:
                    # 获取MIPROv2优化后的最终评估建议
                    logger.info("🔍 调试：开始获取DSPy评估建议...")
                    dspy_suggestions = await self._get_final_evaluation_suggestions(
                        optimized_program, processed_data, optimizer, current_framework
                    )
                    logger.info(f"🔍 调试：DSPy建议长度：{len(str(dspy_suggestions))}")
                    
                    # 使用框架增强器
                    logger.info("🔍 调试：开始导入框架增强器...")
                    from framework_enhancer import FrameworkEnhancer
                    enhancer = FrameworkEnhancer()
                    logger.info("🔍 调试：框架增强器导入成功")
                    
                    # 构建MIPROv2 JSON路径
                    mipro_json_path = "D:\\五岳编程框架\\middle-report\\examples\\models\\optimized_miprov2.json"
                    logger.info(f"🔍 调试：MIPROv2 JSON路径：{mipro_json_path}")
                    
                    ## 🔧 添加断点调试
                    ##import pdb; pdb.set_trace()
                    
                    logger.info("🔍 调试：开始框架增强...")
                    enhanced_framework, enhancement_applied = await enhancer.enhance_framework(
                        current_framework=current_framework,
                        dspy_suggestions=dspy_suggestions,
                        mipro_json_path=mipro_json_path,
                        llm_client=llm_client,
                        iteration=iteration + 1
                    )
                    logger.info(f"🔍 调试：框架增强结果：{'成功' if enhancement_applied else '失败'}")
                    
                    if enhancement_applied:
                        current_framework = enhanced_framework
                        logger.info(f"✅ 框架增强成功，新框架长度：{len(current_framework)} 字符")
                    else:
                        logger.warning("⚠️ 框架增强失败，保持当前框架")
                    
                    # 记录建议历史
                    self.suggestion_history.append({
                        'iteration': iteration + 1,
                        'score': score,
                        'dspy_suggestions': dspy_suggestions,
                        'enhancement_applied': enhancement_applied
                    })
                    
                except Exception as e:
                    logger.error(f"❌ 框架增强过程中发生错误：{e}")
                    import traceback
                    logger.error(f"详细错误信息：{traceback.format_exc()}")
                    
                    # 记录失败的建议历史
                    self.suggestion_history.append({
                        'iteration': iteration + 1,
                        'score': score,
                        'dspy_suggestions': "",
                        'enhancement_applied': False
                    })
            else:
                logger.info(f"🔍 调试：这是最后一轮（{iteration+1}/{self.max_iterations}），跳过框架增强")
            
            # 更新最佳结果
            if score > best_score:
                best_score = score
                best_framework = current_framework
                best_program = optimized_program
                logger.info(f"🔥 新的最佳分数：{best_score:.3f}")
            
            # 记录框架演进
            self.framework_evolution.append({
                'iteration': iteration + 1,
                'framework': current_framework,
                'length': len(current_framework),
                'source': 'enhanced' if iteration < self.max_iterations - 1 else 'final',
                'enhancement_applied': enhancement_applied if 'enhancement_applied' in locals() else False
            })
            
            # 记录训练历史
            iteration_time = time.time() - iteration_start_time
            self.training_history.append({
                'iteration': iteration + 1,
                'average_score': score,
                'prompt': current_framework,
                'suggestions_count': len(str(dspy_suggestions)) if 'dspy_suggestions' in locals() else 0,
                'duration_seconds': iteration_time
            })
            
            logger.info(f"\n⏱️  第{iteration+1}轮完成，耗时：{iteration_time:.1f}秒")
            logger.info(f"📈 本轮分数：{score:.3f} {'🔥' if score > best_score else '📊'}")
            
            # 检查收敛
            if score >= self.convergence_threshold:
                logger.info(f"🎯 达到收敛阈值 {score:.3f} >= {self.convergence_threshold}, 提前停止训练")
                break
        
        total_training_time = time.time() - training_start_time
        
        logger.info("\n🎊 双重优化训练完成！")
        logger.info(f"📊 最终结果：")
        logger.info(f"   - 最佳分数：{best_score:.3f}")
        logger.info(f"   - 总迭代轮次：{len(self.training_history)}")
        logger.info(f"   - 框架演进次数：{len(self.framework_evolution)}")
        logger.info(f"   - 累计建议数：{len(self.suggestion_history)}")
        logger.info(f"   - 总训练时间：{total_training_time:.1f}秒")
        logger.info(f"   - 平均每轮时间：{total_training_time/len(self.training_history):.1f}秒")
        
        return {
            'best_prompt': best_framework,
            'best_score': best_score,
            'best_program': best_program,
            'training_history': self.training_history,
            'suggestion_history': self.suggestion_history,
            'framework_evolution': self.framework_evolution,
            'mipro_instruction_history': self.mipro_instruction_history
        }
    
    async def _get_final_evaluation_suggestions(self, optimized_program, test_data, optimizer, current_framework):
        """
        获取MIPROv2优化后的最终评估建议
        
        这里的建议来自优化程序的最终质量评估，而不是额外的评估
        """
        try:
            logger.info("🔍 获取MIPROv2优化后的最终评估建议...")
            
            # 使用优化程序生成一个测试报告
            test_input = test_data[0].get('input_data', {}) if test_data else {}
            test_template = test_data[0].get('template', '') if test_data else ''
            
            # 生成报告
            test_report = await optimizer._generate_with_optimized_program(
                optimized_program, test_input, current_framework
            )
            
            # 使用DSPy评估器获取最终评估建议
            if self.dspy_evaluator and test_template:
                eval_result = await self.dspy_evaluator.evaluate_with_dspy(test_report, test_template)
                
                if isinstance(eval_result, dict) and 'improvement_suggestions' in eval_result:
                    suggestions = eval_result['improvement_suggestions']
                    logger.info(f"✅ 获得最终评估建议：{len(str(suggestions))} 字符")
                    return suggestions
            
            return ""
            
        except Exception as e:
            logger.error(f"❌ 获取最终评估建议失败：{e}")
            return ""
