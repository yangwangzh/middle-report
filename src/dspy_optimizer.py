"""
基于DSPy框架的智能提示词优化器

使用DSPy的先进提示词工程能力来优化中观分析报告生成。
"""

import asyncio
import logging
import numpy as np
from typing import List, Dict, Any, Optional
import json

# DSPy imports
try:
    import dspy
    from dspy import Example
    DSPY_AVAILABLE = True
except ImportError:
    DSPY_AVAILABLE = False
    logging.warning("DSPy未安装，将使用传统优化方法")

try:
    from .prompt_validator import PromptValidator
except ImportError:
    from prompt_validator import PromptValidator

logger = logging.getLogger(__name__)


class MacroAnalysisSignature(dspy.Signature):
    """
    中观分析报告生成的DSPy签名
    定义输入输出的结构化接口
    """
    company_name = dspy.InputField(desc="公司名称")
    company_info = dspy.InputField(desc="公司基本面信息")
    financial_info = dspy.InputField(desc="财务状况分析")
    industry_info = dspy.InputField(desc="行业环境分析") 
    market_info = dspy.InputField(desc="市场地位分析")
    policy_info = dspy.InputField(desc="政策影响分析")
    regional_info = dspy.InputField(desc="区域因素分析")
    supply_chain_info = dspy.InputField(desc="产业链分析")
    analysis_requirements = dspy.InputField(desc="分析要求和框架指导")
    
    macro_analysis = dspy.OutputField(desc="专业的中观投资分析报告，包含产业链视角、区域发展分析、财务质量评估和投资建议")


class StructuredMacroAnalysisModule(dspy.Module):
    """
    结构化的中观分析模块
    使用DSPy的链式思考能力生成高质量分析报告
    """
    
    def __init__(self):
        super().__init__()
        self.generate_analysis = dspy.ChainOfThought(MacroAnalysisSignature)
    
    def forward(self, company_name: str, agent_reports: Dict[str, str], analysis_requirements: str = "") -> dspy.Prediction:
        """
        前向传播，生成中观分析报告
        
        Args:
            company_name: 公司名称
            agent_reports: 各维度分析报告字典
            analysis_requirements: 分析要求
        
        Returns:
            DSPy预测结果
        """
        # 提取各维度信息
        company_info = agent_reports.get("company_agent", "")
        financial_info = agent_reports.get("financial_agent", "")
        industry_info = agent_reports.get("industry_agent", "")
        market_info = agent_reports.get("market_agent", "")
        policy_info = agent_reports.get("policy_agent", "")
        regional_info = agent_reports.get("regional_agent", "")
        supply_chain_info = agent_reports.get("supply_chain_agent", "")
        
        # 默认分析要求
        if not analysis_requirements:
            analysis_requirements = """
            请从以下维度进行系统性中观分析：
            1. 产业链分析：上中下游的结构性机会与挑战，产业链整合优势
            2. 区域发展：政策红利、区域竞争格局、协同效应
            3. 财务质量：盈利质量、资本效率、现金流健康度
            4. 投资价值：基于周期位置的时点判断、目标价和投资逻辑
            5. 风险评估：关键风险点识别与应对策略
            
            输出要求：结构清晰、逻辑连贯、数据支撑、结论明确
            """
        
        return self.generate_analysis(
            company_name=company_name,
            company_info=company_info,
            financial_info=financial_info,
            industry_info=industry_info,
            market_info=market_info,
            policy_info=policy_info,
            regional_info=regional_info,
            supply_chain_info=supply_chain_info,
            analysis_requirements=analysis_requirements
        )


class DSPyPromptOptimizer:
    """
    基于DSPy的智能提示词优化器
    """
    
    def __init__(self, llm_client=None, metric_config=None):
        """
        初始化DSPy优化器
        
        Args:
            llm_client: LLM客户端，用于配置DSPy的语言模型
            metric_config: 度量配置字典，包含权重和阈值设置
        """
        self.llm_client = llm_client
        self.validator = PromptValidator()
        self.module = None
        self.optimizer = None
        self.training_examples = []
        
        # 度量配置
        self.metric_config = metric_config or {
            "ai_feedback_weight": 0.5,
            "rule_based_weight": 0.35,
            "trace_constraint_weight": 0.15,
            "max_trace_hops": 8,
            "variable_penalty_per_missing": 0.05,
            "enable_ai_feedback": True,
            "enable_trace_constraints": True
        }
        
        # 初始化AI反馈评估器（用于度量）
        self.ai_evaluator = None
        
        if not DSPY_AVAILABLE:
            logger.error("❌ DSPy框架未安装，无法使用智能优化功能")
            return
        
        # 配置DSPy语言模型
        self._configure_dspy_lm()
        
        # 初始化AI评估器
        if self.metric_config["enable_ai_feedback"]:
            self._init_ai_evaluator()
        
        # 初始化模块和优化器
        self.module = StructuredMacroAnalysisModule()
        self.optimizer = dspy.teleprompt.BootstrapFewShot(
            metric=self._evaluation_metric,
            max_bootstrapped_demos=4,
            max_labeled_demos=8
        )
        
        logger.info("🚀 DSPy智能提示词优化器初始化完成")
        logger.info(f"📊 度量配置: AI反馈={self.metric_config['ai_feedback_weight']:.1%}, "
                   f"规则={self.metric_config['rule_based_weight']:.1%}, "
                   f"Trace={self.metric_config['trace_constraint_weight']:.1%}")
    
    def _configure_dspy_lm(self):
        """配置DSPy的语言模型"""
        try:
            if self.llm_client:
                # 创建自定义的DSPy语言模型适配器
                class CustomDSPyLM(dspy.LM):
                    def __init__(self, llm_client):
                        self.llm_client = llm_client
                        super().__init__("custom-llm")
                    
                    async def generate(self, prompt, **kwargs):
                        """异步生成文本"""
                        if hasattr(self.llm_client, "generate"):
                            return await self.llm_client.generate(prompt, **kwargs)
                        elif hasattr(self.llm_client, "generate_text"):
                            return await self.llm_client.generate_text(prompt, **kwargs)
                        else:
                            raise AttributeError("LLM client must provide 'generate' or 'generate_text'")
                    
                    def __call__(self, prompt, **kwargs):
                        """同步调用接口"""
                        try:
                            loop = asyncio.get_event_loop()
                        except RuntimeError:
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                        
                        return loop.run_until_complete(self.generate(prompt, **kwargs))
                
                # 设置自定义语言模型
                custom_lm = CustomDSPyLM(self.llm_client)
                dspy.configure(lm=custom_lm)
                logger.info("✅ 已配置自定义DSPy语言模型")
            else:
                # 使用默认配置（需要用户自行配置OpenAI等）
                logger.warning("⚠️  未提供LLM客户端，请确保已配置DSPy的默认语言模型")
        
        except Exception as e:
            logger.error(f"❌ 配置DSPy语言模型失败: {e}")
            # 回退到模拟模式
            logger.info("🔄 回退到传统优化模式")
    
    def _init_ai_evaluator(self):
        """初始化AI反馈评估器"""
        try:
            try:
                from .dspy_evaluator import DSPyEnhancedEvaluator
            except ImportError:
                from dspy_evaluator import DSPyEnhancedEvaluator
            
            self.ai_evaluator = DSPyEnhancedEvaluator(
                llm_client=self.llm_client, 
                use_dspy=True
            )
            logger.info("✅ AI反馈评估器初始化成功")
        except Exception as e:
            logger.error(f"❌ AI反馈评估器初始化失败: {e}")
            self.metric_config["enable_ai_feedback"] = False
    
    def _evaluation_metric(self, example: Example, prediction: dspy.Prediction, trace=None) -> float:
        """
        混合评估指标函数：AI反馈 + 规则评分 + Trace约束
        
        Args:
            example: 训练样例
            prediction: 模型预测结果
            trace: 执行轨迹
        
        Returns:
            评估分数 (0-1)
        """
        try:
            # 获取生成的分析报告
            generated_analysis = prediction.macro_analysis if hasattr(prediction, 'macro_analysis') else str(prediction)
            expected_analysis = example.macro_analysis if hasattr(example, 'macro_analysis') else ""
            
            # 1. 规则评分（基础质量保障）
            rule_score = self._calculate_rule_based_score(generated_analysis, expected_analysis)
            
            # 2. AI反馈评分（任务对齐的主观质量）
            ai_feedback_score = 0.5  # 默认中性分
            if self.metric_config["enable_ai_feedback"] and self.ai_evaluator:
                ai_feedback_score = self._calculate_ai_feedback_score(generated_analysis, expected_analysis)
            
            # 3. Trace约束评分（过程与输入约束）
            trace_score = 0.5  # 默认中性分
            if self.metric_config["enable_trace_constraints"] and trace:
                trace_score = self._calculate_trace_constraint_score(trace, example)
            
            # 混合评分
            weights = self.metric_config
            final_score = (
                weights["ai_feedback_weight"] * ai_feedback_score +
                weights["rule_based_weight"] * rule_score +
                weights["trace_constraint_weight"] * trace_score
            )
            
            # 详细日志
            logger.debug(
                f"📊 混合评估: 总分={final_score:.3f} "
                f"[AI反馈={ai_feedback_score:.3f}({weights['ai_feedback_weight']:.1%}), "
                f"规则={rule_score:.3f}({weights['rule_based_weight']:.1%}), "
                f"Trace={trace_score:.3f}({weights['trace_constraint_weight']:.1%})]"
            )
            
            return final_score
        
        except Exception as e:
            logger.error(f"❌ 混合评估指标计算失败: {e}")
            return 0.0
    
    def _evaluate_length(self, text: str) -> float:
        """评估文本长度合理性"""
        length = len(text)
        if 800 <= length <= 2000:
            return 1.0
        elif 500 <= length < 800 or 2000 < length <= 3000:
            return 0.8
        elif 300 <= length < 500 or 3000 < length <= 4000:
            return 0.6
        else:
            return 0.3
    
    def _evaluate_structure(self, text: str) -> float:
        """评估结构完整性"""
        required_elements = [
            "产业链", "上游", "下游", "中游",
            "财务", "投资", "风险", "建议",
            "区域", "政策", "市场"
        ]
        
        found_elements = sum(1 for element in required_elements if element in text)
        return found_elements / len(required_elements)
    
    def _evaluate_terminology(self, text: str) -> float:
        """评估专业术语使用"""
        professional_terms = [
            "ROE", "ROIC", "毛利率", "净利率", "负债率",
            "市占率", "产能利用率", "现金流", "估值",
            "PE", "PB", "EV/EBITDA", "同比", "环比"
        ]
        
        found_terms = sum(1 for term in professional_terms if term in text)
        return min(found_terms / 5, 1.0)  # 至少使用5个专业术语得满分
    
    def _evaluate_coherence(self, text: str) -> float:
        """评估逻辑连贯性（简化版）"""
        # 检查段落结构
        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
        if len(paragraphs) < 3:
            return 0.5
        
        # 检查连接词使用
        connectors = ["因此", "由于", "基于", "综合", "总体", "从", "通过", "结合"]
        connector_count = sum(1 for conn in connectors if conn in text)
        
        return min(connector_count / 3, 1.0)
    
    def _calculate_rule_based_score(self, generated_analysis: str, expected_analysis: str) -> float:
        """
        计算规则评分（原有的多维度评估）
        
        Args:
            generated_analysis: 生成的分析报告
            expected_analysis: 期望的分析报告
        
        Returns:
            规则评分 (0-1)
        """
        scores = []
        
        # 1. 长度合理性
        length_score = self._evaluate_length(generated_analysis)
        scores.append(length_score)
        
        # 2. 结构完整性
        structure_score = self._evaluate_structure(generated_analysis)
        scores.append(structure_score)
        
        # 3. 专业术语使用
        terminology_score = self._evaluate_terminology(generated_analysis)
        scores.append(terminology_score)
        
        # 4. 逻辑连贯性
        coherence_score = self._evaluate_coherence(generated_analysis)
        scores.append(coherence_score)
        
        # 5. 与期望输出的相似度（如果有）
        if expected_analysis:
            similarity_score = self._evaluate_similarity(generated_analysis, expected_analysis)
            scores.append(similarity_score)
        
        rule_score = np.mean(scores)
        logger.debug(f"🔧 规则评分: {rule_score:.3f} (长度:{length_score:.2f}, 结构:{structure_score:.2f}, 术语:{terminology_score:.2f}, 连贯:{coherence_score:.2f})")
        
        return rule_score
    
    def _calculate_ai_feedback_score(self, generated_analysis: str, expected_analysis: str) -> float:
        """
        计算AI反馈评分（使用DSPy增强评估器）
        
        Args:
            generated_analysis: 生成的分析报告
            expected_analysis: 期望的分析报告
        
        Returns:
            AI反馈评分 (0-1)
        """
        try:
            # 使用DSPy增强评估器进行智能评估
            import asyncio
            
            # 创建事件循环（如果不存在）
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            # 执行异步评估
            evaluation_result = loop.run_until_complete(
                self.ai_evaluator.evaluate_with_dspy(generated_analysis, expected_analysis or generated_analysis)
            )
            
            ai_score = evaluation_result.get('total_score', 0.5)
            logger.debug(f"🧠 AI反馈评分: {ai_score:.3f}")
            
            return ai_score
        
        except Exception as e:
            logger.warning(f"⚠️  AI反馈评分失败，使用默认分数: {e}")
            return 0.5
    
    def _calculate_trace_constraint_score(self, trace, example: Example) -> float:
        """
        计算Trace约束评分（过程与输入约束验证）
        
        Args:
            trace: DSPy执行轨迹
            example: 训练样例
        
        Returns:
            Trace约束评分 (0-1)
        """
        try:
            scores = []
            
            # 1. 变量引用完整性检查
            variable_score = self._check_variable_completeness(trace, example)
            scores.append(variable_score)
            
            # 2. 步数控制检查
            hop_score = self._check_hop_count(trace)
            scores.append(hop_score)
            
            # 3. 结构要素命中检查
            structure_hit_score = self._check_structure_hits_in_trace(trace)
            scores.append(structure_hit_score)
            
            trace_score = np.mean(scores)
            logger.debug(f"🔍 Trace约束评分: {trace_score:.3f} (变量:{variable_score:.2f}, 步数:{hop_score:.2f}, 结构:{structure_hit_score:.2f})")
            
            return trace_score
        
        except Exception as e:
            logger.warning(f"⚠️  Trace约束评分失败，使用默认分数: {e}")
            return 0.5
    
    def _check_variable_completeness(self, trace, example: Example) -> float:
        """检查变量引用完整性"""
        try:
            required_variables = [
                "company_name", "company_info", "financial_info", 
                "industry_info", "market_info", "policy_info",
                "regional_info", "supply_chain_info"
            ]
            
            # 从trace中提取所有输入文本
            all_inputs = []
            if hasattr(trace, 'steps'):
                for step in trace.steps:
                    if hasattr(step, 'inputs'):
                        all_inputs.extend(str(step.inputs).split())
            
            all_input_text = " ".join(all_inputs).lower()
            
            # 检查每个必需变量是否被使用
            used_variables = []
            for var in required_variables:
                if var.lower() in all_input_text:
                    used_variables.append(var)
            
            completeness_rate = len(used_variables) / len(required_variables)
            
            # 应用惩罚
            missing_count = len(required_variables) - len(used_variables)
            penalty = missing_count * self.metric_config["variable_penalty_per_missing"]
            
            score = max(0, completeness_rate - penalty)
            return min(1.0, score)
        
        except Exception as e:
            logger.debug(f"变量完整性检查失败: {e}")
            return 0.5
    
    def _check_hop_count(self, trace) -> float:
        """检查步数控制"""
        try:
            hop_count = len(trace.steps) if hasattr(trace, 'steps') else 1
            max_hops = self.metric_config["max_trace_hops"]
            
            if hop_count <= max_hops:
                return 1.0
            else:
                # 超出步数线性扣分
                excess = hop_count - max_hops
                penalty = excess * 0.1  # 每超出1步扣0.1分
                return max(0, 1.0 - penalty)
        
        except Exception as e:
            logger.debug(f"步数检查失败: {e}")
            return 0.5
    
    def _check_structure_hits_in_trace(self, trace) -> float:
        """检查结构要素在trace中的命中情况"""
        try:
            structure_elements = [
                "产业链", "上游", "中游", "下游", "财务", 
                "投资", "风险", "建议", "区域", "政策", "市场"
            ]
            
            # 从trace输出中提取文本
            all_outputs = []
            if hasattr(trace, 'steps'):
                for step in trace.steps:
                    if hasattr(step, 'outputs'):
                        all_outputs.append(str(step.outputs))
            
            all_output_text = " ".join(all_outputs)
            
            # 检查命中的结构要素
            hit_elements = sum(1 for element in structure_elements if element in all_output_text)
            hit_rate = hit_elements / len(structure_elements)
            
            return hit_rate
        
        except Exception as e:
            logger.debug(f"结构命中检查失败: {e}")
            return 0.5
    
    def _evaluate_similarity(self, generated: str, expected: str) -> float:
        """评估与期望输出的相似度（简化版）"""
        # 使用简单的词汇重叠度
        generated_words = set(generated.split())
        expected_words = set(expected.split())
        
        if not expected_words:
            return 0.5
        
        overlap = len(generated_words & expected_words)
        return overlap / len(expected_words)
    
    async def add_training_example(self, input_data: Dict[str, Any], expected_output: str):
        """
        添加训练样例
        
        Args:
            input_data: 输入数据，包含公司信息和各维度报告
            expected_output: 期望的输出分析报告
        """
        if not DSPY_AVAILABLE:
            logger.warning("⚠️  DSPy不可用，跳过训练样例添加")
            return
        
        try:
            company_name = input_data.get("company_name", "")
            agent_reports = input_data.get("agent_reports", {})
            
            example = Example(
                company_name=company_name,
                company_info=agent_reports.get("company_agent", ""),
                financial_info=agent_reports.get("financial_agent", ""),
                industry_info=agent_reports.get("industry_agent", ""),
                market_info=agent_reports.get("market_agent", ""),
                policy_info=agent_reports.get("policy_agent", ""),
                regional_info=agent_reports.get("regional_agent", ""),
                supply_chain_info=agent_reports.get("supply_chain_agent", ""),
                analysis_requirements="",
                macro_analysis=expected_output
            ).with_inputs(
                "company_name", "company_info", "financial_info", 
                "industry_info", "market_info", "policy_info",
                "regional_info", "supply_chain_info", "analysis_requirements"
            )
            
            self.training_examples.append(example)
            logger.info(f"✅ 已添加训练样例，当前样例数: {len(self.training_examples)}")
        
        except Exception as e:
            logger.error(f"❌ 添加训练样例失败: {e}")
    
    async def optimize_module(self) -> Optional[StructuredMacroAnalysisModule]:
        """
        优化DSPy模块
        
        Returns:
            优化后的模块，如果失败则返回None
        """
        if not DSPY_AVAILABLE or not self.training_examples:
            logger.warning("⚠️  DSPy不可用或无训练样例，跳过优化")
            return None
        
        try:
            logger.info(f"🚀 开始DSPy模块优化，训练样例数: {len(self.training_examples)}")
            
            # 执行优化
            optimized_module = self.optimizer.compile(
                self.module, 
                trainset=self.training_examples
            )
            
            logger.info("✅ DSPy模块优化完成")
            return optimized_module
        
        except Exception as e:
            logger.error(f"❌ DSPy模块优化失败: {e}")
            return None
    
    async def generate_with_dspy(self, company_name: str, agent_reports: Dict[str, str]) -> str:
        """
        使用DSPy模块生成中观分析报告
        
        Args:
            company_name: 公司名称
            agent_reports: 各维度分析报告
        
        Returns:
            生成的中观分析报告
        """
        if not DSPY_AVAILABLE or not self.module:
            logger.warning("⚠️  DSPy不可用，回退到传统生成方法")
            return "DSPy不可用，无法生成分析报告"
        
        try:
            # 使用DSPy模块生成
            prediction = self.module(company_name, agent_reports)
            
            if hasattr(prediction, 'macro_analysis'):
                generated_report = prediction.macro_analysis
            else:
                generated_report = str(prediction)
            
            logger.info("✅ DSPy分析报告生成成功")
            return generated_report
        
        except Exception as e:
            logger.error(f"❌ DSPy分析报告生成失败: {e}")
            return f"生成失败: {str(e)}"
    
    def get_optimization_stats(self) -> Dict[str, Any]:
        """获取优化统计信息"""
        return {
            "dspy_available": DSPY_AVAILABLE,
            "training_examples_count": len(self.training_examples),
            "module_initialized": self.module is not None,
            "optimizer_initialized": self.optimizer is not None,
            "llm_client_configured": self.llm_client is not None
        }


async def test_dspy_optimizer():
    """测试DSPy优化器"""
    if not DSPY_AVAILABLE:
        print("❌ DSPy未安装，无法测试")
        return
    
    print("🧪 测试DSPy智能提示词优化器")
    
    # 创建优化器
    optimizer = DSPyPromptOptimizer()
    
    # 添加测试样例
    test_input = {
        "company_name": "测试公司",
        "agent_reports": {
            "company_agent": "公司基本信息测试",
            "financial_agent": "财务分析测试", 
            "industry_agent": "行业分析测试",
            "market_agent": "市场分析测试",
            "policy_agent": "政策分析测试",
            "regional_agent": "区域分析测试",
            "supply_chain_agent": "产业链分析测试"
        }
    }
    
    expected_output = """
    测试公司中观分析：
    从产业链角度看，公司具备一定优势...
    财务状况稳健，现金流良好...
    投资建议：建议关注...
    """
    
    await optimizer.add_training_example(test_input, expected_output)
    
    # 生成报告测试
    generated = await optimizer.generate_with_dspy("测试公司", test_input["agent_reports"])
    print(f"生成报告长度: {len(generated)} 字符")
    
    # 显示统计信息
    stats = optimizer.get_optimization_stats()
    print(f"优化器状态: {stats}")
    
    print("✅ DSPy优化器测试完成!")


if __name__ == "__main__":
    asyncio.run(test_dspy_optimizer())
