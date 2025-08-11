"""
提示词优化器

用于迭代优化中观分析报告生成的写作纲领，通过与模板报告对比进行改进。
"""

import numpy as np
from typing import Dict, Any, List
import asyncio
import logging

logger = logging.getLogger(__name__)


class PromptOptimizer:
    """
    提示词优化器
    通过与模板报告对比，迭代优化中观分析报告生成的写作纲领。
    """
    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9):
        """
        初始化提示词优化器
        
        Args:
            learning_rate: 学习率，控制提示词调整幅度
            momentum: 动量参数，保持优化方向一致性
        """
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.prompt_components = {
            'context_setup': "作为专业的中观分析师，你需要深入理解各Agent报告的核心观点和数据，识别报告间的关联性和矛盾点。",
            'analysis_framework': "分析必须体现系统性思维，从产业链到公司到跨领域的系统性分析；整合技术、产能、市场、政策等多维度信息；提供基于系统性分析的投资价值判断；预测基于多维度分析的发展前景。",
            'integration_logic': "优先整合行业分析报告的核心数据，然后结合地域和供应链报告补充区域和产业链视角，最后加入政策和市场报告提供宏观背景。",
            'output_format': "生成一个中观分析段落，结构清晰，逻辑连贯，语言专业简洁。"
        }
        self.velocity = {k: 0.0 for k in self.prompt_components.keys()}
        self.best_prompt = self._build_prompt()
        self.best_score = 0.0

    def _build_prompt(self) -> str:
        """构建完整提示词"""
        return "\n\n".join(self.prompt_components.values())

    async def optimize(self, current_prompt: str, evaluation_scores: Dict[str, float], 
                      improvement_areas: Dict[str, bool], training_data: Dict[str, Any]) -> str:
        """
        优化提示词
        
        Args:
            current_prompt: 当前提示词
            evaluation_scores: 评估得分
            improvement_areas: 需要改进的领域
            training_data: 训练数据
        
        Returns:
            优化后的提示词
        """
        total_score = evaluation_scores.get('total_score', 0.0)
        if total_score > self.best_score:
            self.best_score = total_score
            self.best_prompt = current_prompt
            logger.info(f"✅ 提示词优化: 新最佳分数 {total_score:.3f}")
        
        # 针对性优化
        optimized_components = self.prompt_components.copy()
        for area, needs_improvement in improvement_areas.items():
            if needs_improvement:
                if area == 'systemic_thinking':
                    optimized_components['analysis_framework'] = self._enhance_systemic_thinking(optimized_components['analysis_framework'])
                elif area == 'multi_dimensional_integration':
                    optimized_components['integration_logic'] = self._enhance_multi_dimensional_integration(optimized_components['integration_logic'])
                elif area == 'investment_insight':
                    optimized_components['analysis_framework'] = self._enhance_investment_insight(optimized_components['analysis_framework'])
                elif area == 'cross_industry_perspective':
                    optimized_components['analysis_framework'] = self._enhance_cross_industry_perspective(optimized_components['analysis_framework'])
        
        # 应用动量优化
        for component_name in optimized_components:
            change = self._calculate_component_change(optimized_components[component_name], 
                                                    self.prompt_components[component_name])
            self.velocity[component_name] = self.momentum * self.velocity[component_name] + self.learning_rate * change
            optimized_components[component_name] = self._apply_change(optimized_components[component_name], 
                                                                   self.velocity[component_name])
        
        self.prompt_components = optimized_components
        return self._build_prompt()

    def _calculate_component_change(self, new_component: str, old_component: str) -> float:
        """计算组件变化量（简化版）"""
        # 简单的变化量计算，实际应用中可以使用更复杂的文本差异分析
        if new_component == old_component:
            return 0.0
        return 1.0 if len(new_component) > len(old_component) else -1.0

    def _apply_change(self, component: str, velocity: float) -> str:
        """应用变化（简化版）"""
        # 实际应用中可以根据速度调整文本内容
        return component

    def _enhance_systemic_thinking(self, framework: str) -> str:
        """增强系统性思维指导"""
        return framework + " 特别强调从宏观到微观的系统性分析，确保产业链、公司和跨领域分析形成完整逻辑链。"

    def _enhance_multi_dimensional_integration(self, logic: str) -> str:
        """增强多维度整合指导"""
        return logic + " 确保技术、产能、市场和政策等多维度信息被充分整合，避免单一视角分析。"

    def _enhance_investment_insight(self, framework: str) -> str:
        """增强投资洞察指导"""
        return framework + " 必须基于系统性分析提供明确的的投资价值判断，突出潜在回报和增长点。"

    def _enhance_cross_industry_perspective(self, framework: str) -> str:
        """增强跨行业视角指导"""
        return framework + " 分析必须包含跨行业视角，识别相关行业的影响和潜在机会。"

    async def optimize_iteration(self, current_prompt: str, training_data: List[Dict[str, Any]], 
                               evaluator: Any, generator: Any) -> tuple[str, float]:
        """
        单次优化迭代
        
        Args:
            current_prompt: 当前提示词
            training_data: 训练数据
            evaluator: 评估器
            generator: 报告生成器
        
        Returns:
            优化后的提示词和本次迭代的平均得分
        """
        logger.info(f"🔧 开始提示词优化迭代")
        logger.info(f"📝 当前提示词长度: {len(current_prompt)} 字符")
        logger.info(f"📊 处理样本数量: {len(training_data)} 个")
        
        # 生成报告
        logger.info(f"📝 步骤2.1: 使用当前提示词生成报告...")
        # 提取input_data部分传递给生成器
        batch_input_data = [data.get('input_data', {}) for data in training_data]
        generated_reports = await generator.generate_batch(current_prompt, batch_input_data)
        logger.info(f"✅ 报告生成完成，生成了 {len(generated_reports)} 个报告")
        
        # 评估报告
        logger.info(f"📊 步骤2.2: 评估生成的报告...")
        scores = evaluator.evaluate_batch(generated_reports, 
                                        [data['template'] for data in training_data])
        
        # 计算平均得分
        avg_score = np.mean([s['total_score'] for s in scores])
        logger.info(f"📊 评估完成，平均得分: {avg_score:.3f}")
        
        # 显示详细得分
        for i, score in enumerate(scores):
            logger.info(f"   样本{i+1}: 总分={score['total_score']:.3f}, 系统性={score['systemic_thinking']:.3f}, 多维度={score['multi_dimensional_integration']:.3f}, 投资洞察={score['investment_insight']:.3f}")
        
        # 分析改进领域
        improvement_areas = self._aggregate_improvement_areas(scores)
        
        # 优化提示词
        optimized_prompt = await self.optimize(current_prompt, {'total_score': avg_score}, 
                                             improvement_areas, training_data[0])
        
        return optimized_prompt, avg_score
    

    async def optimize_population(
        self,
        base_prompt: str,
        training_batch: List[Dict[str, Any]],
        evaluator,
        generator,
        population_size: int = 6,
        topk: int = 3,
        generations: int = 3,
        template_key: str = "template"
    ) -> str:
        """
        进化式提示词优化：多候选 -> 评估 -> 保留TopK -> 交叉+变异
        返回最后一代中的最佳提示词
        """
        # 1) 初始种群（基于组件顺序和展开程度的变体）
        population = self._spawn_population(base_prompt, population_size)

        best_prompt = base_prompt
        best_score = -1.0

        for _ in range(generations):
            # 2) 评估当前种群
            scored = []
            for p in population:
                # 用小批次进行评估（减少开销）
                batch_inputs = [x.get("input_data", {}) for x in training_batch]
                template_reports = [x.get(template_key, x.get("target_output", "")) for x in training_batch]

                # 生成与评分（取平均分）
                gen_reports = await generator.generate_batch(p, batch_inputs)
                scores = [
                    evaluator.evaluate(g, t).get("total_score", 0.0)
                    for g, t in zip(gen_reports, template_reports)
                ]  
                mean_score = float(np.mean(scores)) if scores else 0.0
                scored.append((mean_score, p))

                if mean_score > best_score:
                    best_score = mean_score
                    best_prompt = p

            # 3) 选择TopK
            scored.sort(key=lambda x: x[0], reverse=True)
            elites = [p for _, p in scored[:topk]]

            # 4) 交叉+变异 产生下一代
            population = self._mutate_and_crossover(elites, population_size)

        return best_prompt
    def _aggregate_improvement_areas(self, scores: List[Dict[str, float]]) -> Dict[str, bool]:
        """
        聚合改进领域
        
        Args:
            scores: 批量评估得分
        
        Returns:
            聚合后的改进领域
        """
        improvement_areas = {}
        for metric in scores[0].keys():
            if metric != 'total_score':
                avg_metric_score = np.mean([s[metric] for s in scores])
                improvement_areas[metric] = avg_metric_score < 0.7
        return improvement_areas
    def _spawn_population(self, base_prompt: str, n: int) -> List[str]:
        """
        基于组件重排/详略控制生成初始种群
        """
        comps = list(self.prompt_components.values())
        variants = []
        for i in range(n):
            # 简单：轮换部分顺序 + 加强/减弱某些句式
            order = np.random.permutation(len(comps))
            seq = [comps[j] for j in order]
            # 控制详略：随机追加"必须包含要点/必须给出两条风险"等硬约束
            suffix = ""
            if np.random.rand() < 0.5:
                suffix = "\n必须包含：产业链要点、公司优势、跨领域影响、发展前景、两条以上风险。"
            variants.append("\n\n".join(seq) + suffix)
        return variants

    def _mutate_and_crossover(self, elites: List[str], target_size: int) -> List[str]:
        """
        交叉+变异：组装新种群
        """
        next_pop = elites[:]
        while len(next_pop) < target_size:
            a, b = np.random.choice(elites, 2, replace=True)
            # 交叉：取一半句子
            a_parts = [x.strip() for x in a.split("\n") if x.strip()]
            b_parts = [x.strip() for x in b.split("\n") if x.strip()]
            cut_a = len(a_parts) // 2 or 1
            cut_b = len(b_parts) // 2 or 1
            child = "\n".join(a_parts[:cut_a] + b_parts[-cut_b:])

            # 变异：强化某些约束提示
            if np.random.rand() < 0.5:
                child += "\n强调：给出量化数据与对比，并列出3条风险。"
            next_pop.append(child)
        return next_pop[:target_size]