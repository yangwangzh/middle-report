"""
基于DSPy的智能提示词优化器

支持多种DSPy优化策略的组合使用，包括BootstrapFewShot、BootstrapFewShotWithRandomSearch和MIPROv2。
"""

import dspy
import asyncio
import logging
import numpy as np
from typing import Dict, Any, List, Optional
import inspect

logger = logging.getLogger(__name__)

# 处理相对导入问题
try:
    from .dspy_evaluator import DSPyEnhancedEvaluator
except ImportError:
    from dspy_evaluator import DSPyEnhancedEvaluator

# 新增：导入提示词变量校验器（用于可选提示）
try:
    from .prompt_validator import PromptValidator
except ImportError:
    from prompt_validator import PromptValidator

# 新增：默认提示词模板（变量无关的写作指导）
DEFAULT_PROMPT = (
    """
    你是一名资深中观产业分析师，专注于从产业链到公司的系统性投资研究。请基于以下七维整合分析框架（MDIAF），生成一份结构清晰、数据支撑充分、具备前瞻判断与可操作性的投资分析报告。

分析框架与权重分配（总分100%）：

产业链分析（25%）：梳理上下游结构、供需格局、技术壁垒、议价能力。引用产能、集中度（CRn）、自给率等数据。
行业环境（20%）：评估行业增速（CAGR）、技术迭代周期、竞争格局（波特五力）、替代风险。引用第三方机构数据（如IDC、Gartner）。
公司基本面（15%）：分析管理层、研发能力、产能规划、ESG表现。结合专利、研发投入、项目进度。
财务状况（15%）：聚焦ROIC vs WACC、自由现金流、毛利率趋势、资本开支效率。使用3年滚动数据。
市场地位（10%）：评估市场份额（CRn）、客户集中度、品牌溢价、渠道覆盖。对比主要竞争对手。
政策影响（10%）：解读国家及地方政策（补贴、准入、碳排放）、合规风险、地缘政治影响。
区域因素（5%）：分析能源成本、物流效率、产业集群效应、地缘风险。引用电价、运费、关税等数据。
输出结构要求：

【结论】：明确投资评级（推荐/中性/回避）、目标价、上行空间、核心驱动因子（不超过3个）。
【论证】：按上述七维度展开，每点需包含量化对比（公司 vs 行业）、关键数据引用、因果逻辑链。
【风险与对策】：列出2-3项主要风险，每项附敏感性分析与应对策略。
【可操作建议】：包括建仓时点、仓位管理、跟踪指标（月度/季度）。
风格要求：专业、简洁、可操作，避免空泛描述。优先使用表格对比、数据锚定、趋势判断。
    """
).strip()


class MacroAnalysisSignature(dspy.Signature):
    """
    结构化中观分析的DSPy签名
    输入为拼接后的指南+输入摘要，输出为中观分析文本
    """
    input_data = dspy.InputField(desc="结构化输入摘要与指南")
    
    # 按照DSPy期望的严格顺序定义输出字段
    reasoning = dspy.OutputField(desc="分析推理过程")
    macro_analysis = dspy.OutputField(desc="中观分析报告")


class StructuredMacroAnalysisModule(dspy.Module):
    """
    结构化中观分析模块
    用于DSPy优化的核心模块
    """
    
    def __init__(self):
        super().__init__()
        # 使用签名类，便于后续访问 signature 并注入指南
        self.analyzer = dspy.ChainOfThought(MacroAnalysisSignature)
    
    def forward(self, input_data):
        """前向传播，生成中观分析"""
        return self.analyzer(input_data=input_data)


class DSPyPromptOptimizer:
    """
    基于DSPy的智能提示词优化器
    支持多种优化策略的组合使用
    """
    
    def __init__(self, llm_client=None, metric_config=None, optimization_strategy="bootstrap", guideline_mode: str = "variable_free"):
        """
        初始化DSPy优化器
        
        Args:
            llm_client: LLM客户端
            metric_config: 评估指标配置
            optimization_strategy: 优化策略 ("bootstrap", "random_search", "mipro", "combined")
            guideline_mode: 指南模式 ("variable_free" 无变量占位; "templated" 含变量占位)
        """
        self.llm_client = llm_client
        self.optimization_strategy = optimization_strategy
        self.guideline_mode = guideline_mode
        
        # 默认评估指标配置
        self.metric_config = metric_config or {
            'ai_feedback_weight': 0.50,
            'rule_based_weight': 0.35,
            'trace_constraint_weight': 0.15,
            'dspy_evaluator_weight': 0.60,
            'traditional_weight': 0.40
        }
        
        # 新增：提示词校验器（仅用于提示，不强制修复）
        self.validator = PromptValidator()
        self.last_seed_guideline: Optional[str] = None
        
        # 配置DSPy
        self._configure_dspy_lm()
        
        # 初始化评估器
        self.dspy_evaluator = DSPyEnhancedEvaluator(llm_client=llm_client)
        
        logger.info(f"🚀 初始化DSPy优化器")
        logger.info(f"   - 优化策略: {self.optimization_strategy}")
        logger.info(f"   - 指南模式: {self.guideline_mode}")
        logger.info(f"   - AI反馈权重: {self.metric_config['ai_feedback_weight']:.1%}")
        logger.info(f"   - 规则权重: {self.metric_config['rule_based_weight']:.1%}")
        logger.info(f"   - 跟踪约束权重: {self.metric_config['trace_constraint_weight']:.1%}")
    
    def _configure_dspy_lm(self):
        """配置DSPy的语言模型 - 使用标准接口"""
        try:
            import os
            
            # 从环境变量获取配置
            provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
            
            if provider == "deepseek":
                api_key = os.getenv("DEEPSEEK_API_KEY")
                api_base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
                model = "deepseek-chat"
                
                if not api_key:
                    raise ValueError("DEEPSEEK_API_KEY environment variable is required")
                
                # 使用DSPy标准接口配置DeepSeek
                dspy.configure(
                    lm=dspy.LM(
                        model=f'openai/{model}',  # 使用OpenAI兼容格式
                        api_key=api_key,
                        api_base=api_base,
                        max_tokens=5000,
                        temperature=0.1
                    )
                )
                logger.info(f"✅ 已配置DSPy标准接口 - DeepSeek")
                logger.info(f"   - API端点: {api_base}")
                logger.info(f"   - 模型: {model}")
                
            elif provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
                model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
                
                if not api_key:
                    raise ValueError("OPENAI_API_KEY environment variable is required")
                
                dspy.configure(
                    lm=dspy.LM(
                        model=f'openai/{model}',
                        api_key=api_key,
                        max_tokens=2000,
                        temperature=0.1
                    )
                )
                logger.info(f"✅ 已配置DSPy标准接口 - OpenAI")
                logger.info(f"   - 模型: {model}")
                
            else:
                # 回退到自定义适配器（如果需要）
                if self.llm_client:
                    logger.warning(f"⚠️  未支持的LLM提供商: {provider}，使用自定义适配器")
                    # 这里可以保留原来的CustomDSPyLM逻辑作为备用
                    self._configure_custom_lm()
                else:
                    raise ValueError(f"不支持的LLM提供商: {provider}")
            
        except Exception as e:
            logger.error(f"❌ 配置DSPy语言模型失败: {e}")
            # 如果标准接口失败，尝试使用自定义适配器作为备用
            if self.llm_client:
                logger.info("🔄 回退到自定义适配器")
                self._configure_custom_lm()
            else:
                raise

    def _configure_custom_lm(self):
        """备用：配置自定义LM适配器"""
        try:
            if self.llm_client:
                # 创建自定义的DSPy语言模型适配器（兼容prompt/messages）
                class CustomDSPyLM(dspy.LM):
                    def __init__(self, llm_client):
                        self.llm_client = llm_client
                        super().__init__("custom-llm")
                    
                    async def generate(self, prompt=None, messages=None, **kwargs):
                        if prompt is None and messages:
                            prompt = self._messages_to_prompt(messages)
                        if prompt is None:
                            prompt = ""
                        if hasattr(self.llm_client, "generate"):
                            return await self.llm_client.generate(prompt, **kwargs)
                        elif hasattr(self.llm_client, "generate_text"):
                            return await self.llm_client.generate_text(prompt, **kwargs)
                        else:
                            return ""
                    
                    def __call__(self, prompt=None, messages=None, *args, **kwargs):
                        """同步调用接口：在独立后台线程与事件循环中执行，避免已运行事件循环冲突"""
                        import threading
                        import asyncio as _asyncio
                        result_holder = {'result': None}
                        error_holder = {'error': None}

                        def _worker():
                            try:
                                loop = _asyncio.new_event_loop()
                                _asyncio.set_event_loop(loop)
                                async def _task():
                                    return await self.generate(prompt=prompt, messages=messages, **kwargs)
                                res = loop.run_until_complete(_task())
                                result_holder['result'] = res
                            except Exception as _e:
                                error_holder['error'] = _e
                            finally:
                                try:
                                    loop.close()
                                except Exception:
                                    pass

                        t = threading.Thread(target=_worker, daemon=True)
                        t.start()
                        t.join()
                        if error_holder['error'] is not None:
                            raise error_holder['error']
                        return result_holder['result']
                    
                    def _messages_to_prompt(self, messages):
                        """将 OpenAI 风格 messages 列表拼接为纯文本 prompt"""
                        parts = []
                        for m in messages or []:
                            role = m.get("role", "user")
                            content = m.get("content", "")
                            parts.append(f"[{role}] {content}")
                        return "\n".join(parts) or ""
                
                # 设置自定义语言模型
                custom_lm = CustomDSPyLM(self.llm_client)
                dspy.configure(lm=custom_lm)
                logger.info("✅ 已配置自定义DSPy语言模型")
            else:
                # 使用默认配置（需要用户自行配置OpenAI等）
                logger.warning("⚠️  未提供LLM客户端，请确保已配置DSPy的默认语言模型")
        
        except Exception as e:
            logger.error(f"❌ 配置DSPy语言模型失败: {e}")
    
    def _evaluation_metric(self, example, pred, trace=None):
        """
        混合评估指标
        结合AI反馈、规则评估和跟踪约束
        """
        try:
            # 1. AI反馈评估 (50%)
            ai_score = self._evaluate_with_ai_feedback(example, pred)
            
            # 2. 规则评估 (35%)
            rule_score = self._evaluate_rule_based(example, pred)
            
            # 3. 跟踪约束评估 (15%)
            trace_score = self._evaluate_trace_constraints(example, pred, trace)
            
            # 加权计算总分
            total_score = (
                ai_score * self.metric_config['ai_feedback_weight'] +
                rule_score * self.metric_config['rule_based_weight'] +
                trace_score * self.metric_config['trace_constraint_weight']
            )
            
            logger.debug(f"📊 混合评估分数: AI={ai_score:.3f}, 规则={rule_score:.3f}, 跟踪={trace_score:.3f}, 总分={total_score:.3f}")
            
            return total_score
        
        except Exception as e:
            logger.error(f"❌ 评估指标计算失败: {e}")
            return 0.5

    def _evaluate_with_ai_feedback(self, example, pred) -> float:
        """AI反馈评估：使用DSPy增强评估器对生成文本与模板进行智能评分，返回total_score。"""
        try:
            # 生成文本
            if hasattr(pred, 'macro_analysis') and pred.macro_analysis:
                generated_text = pred.macro_analysis
            else:
                generated_text = str(pred)
            # 模板文本
            template_text = None
            try:
                template_text = getattr(example, 'macro_analysis', None)
            except Exception:
                template_text = None
            if not template_text and isinstance(example, dict):
                template_text = example.get('template') or example.get('macro_analysis', '')
            if template_text is None:
                template_text = ''
            # 同步调用DSPy评估
            result = self._evaluate_with_dspy_sync(generated_text, template_text)
            return float(result.get('total_score', 0.5))
        except Exception as e:
            logger.error(f"❌ AI反馈评估失败: {e}")
            return 0.5

    def _evaluate_with_dspy_sync(self, generated_text: str, template_text: str) -> Dict[str, Any]:
        """同步包装对 DSPyEnhancedEvaluator.evaluate_with_dspy 的调用，使用独立线程避免事件循环冲突。"""
        try:
            import threading
            import asyncio as _asyncio
            
            result_holder = {'result': None}
            error_holder = {'error': None}

            def _worker():
                try:
                    # 创建新的事件循环，避免与主线程冲突
                    loop = _asyncio.new_event_loop()
                    _asyncio.set_event_loop(loop)
                    
                    async def _task():
                        return await self.dspy_evaluator.evaluate_with_dspy(generated_text, template_text)
                    
                    result = loop.run_until_complete(_task())
                    result_holder['result'] = result
                except Exception as _e:
                    error_holder['error'] = _e
                finally:
                    try:
                        loop.close()
                    except Exception:
                        pass

            # 在独立线程中运行异步评估
            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            t.join()

            if error_holder['error'] is not None:
                raise error_holder['error']
            
            return result_holder['result']
            
        except Exception as e:
            logger.error(f"❌ 同步DSPy评估调用失败，回退传统评估: {e}")
            return self.dspy_evaluator.evaluate(generated_text, template_text)

    def _evaluate_rule_based(self, example, pred) -> float:
        """规则评估：长度、结构、术语、连贯性四项加权。"""
        try:
            text = getattr(pred, 'macro_analysis', None) or str(pred)
            length_score = self._evaluate_length(text)
            structure_score = self._evaluate_structure(text)
            terminology_score = self._evaluate_terminology(text)
            coherence_score = self._evaluate_coherence(text)
            return (
                0.25 * length_score +
                0.30 * structure_score +
                0.25 * terminology_score +
                0.20 * coherence_score
            )
        except Exception as e:
            logger.error(f"❌ 规则评估失败: {e}")
            return 0.5

    def _evaluate_length(self, text: str) -> float:
        if len(text) < 120:
            return 0.3
        if len(text) < 600:
            return 0.7
        if len(text) < 1200:
            return 0.9
        return 0.8

    def _evaluate_structure(self, text: str) -> float:
        indicators = ['首先', '其次', '最后', '综上所述', '因此', '然而']
        count = sum(1 for w in indicators if w in text)
        return min(count / 3.0, 1.0)

    def _evaluate_terminology(self, text: str) -> float:
        terms = ['产业链', '市场', '政策', '技术', '投资', '分析', '风险', '对比', '结论']
        count = sum(1 for t in terms if t in text)
        return min(count / 5.0, 1.0)

    def _evaluate_coherence(self, text: str) -> float:
        sentences = [s for s in text.split('。') if s.strip()]
        if len(sentences) < 3:
            return 0.5
        return 0.8
    
    def _evaluate_trace_constraints(self, example, pred, trace):
        """评估跟踪约束"""
        try:
            score = 0.0
            count = 0
            
            # 变量完整性：variable_free 模式给中性分；templated 模式按旧逻辑
            if self.guideline_mode == "variable_free":
                score += 0.5
                count += 1
            else:
                if self._check_variable_completeness(example, pred):
                    score += 1.0
                    count += 1
            
            # 跳数
            hop_score = self._check_hop_count(trace)
            score += hop_score
            count += 1
            
            # 结构命中
            structure_score = self._check_structure_hits_in_trace(trace)
            score += structure_score
            count += 1
            
            return score / count if count > 0 else 0.5
        
        except Exception as e:
            logger.error(f"❌ 跟踪约束评估失败: {e}")
            return 0.5
    
    def _check_variable_completeness(self, example, pred):
        """检查变量完整性"""
        # 检查是否所有必需的输入变量存在于示例的输入中
        required_vars = ['company_name', 'company_agent', 'industry_agent', 'financial_agent', 'market_agent', 'policy_agent', 'regional_agent', 'supply_chain_agent']
        example_str = str(example)
        return all(var in example_str for var in required_vars)
    
    def _check_hop_count(self, trace):
        """检查跳数"""
        if trace is None:
            return 0.5
        # 简单的跳数评估
        return min(len(str(trace)) / 1000, 1.0)
    
    def _check_structure_hits_in_trace(self, trace):
        """检查跟踪中的结构命中"""
        if trace is None:
            return 0.5
        # 简单的结构检查
        return 0.7
    
    async def optimize_prompt(self, training_data: List[Dict[str, Any]], 
                            initial_prompt: str = None) -> tuple[str, float]:
        """
        优化提示词（在变量无关指南模式下，只优化写作指导）
        """
        logger.info(f"🚀 开始DSPy提示词优化")
        logger.info(f"   - 优化策略: {self.optimization_strategy}")
        logger.info(f"   - 指南模式: {self.guideline_mode}")
        logger.info(f"   - 训练样本数: {len(training_data)}")
        
        # 指南种子（用于指导DSPy自举/搜索，并注入到训练样本中）
        seed_guideline = (initial_prompt or DEFAULT_PROMPT).strip()
        self.last_seed_guideline = seed_guideline
        logger.info(f"🧠 使用指南种子（长度={len(seed_guideline)}）驱动优化")
        
        # 准备训练数据（将指南种子与输入摘要一并提供给DSPy）
        logger.info("🧱 准备训练样本 -> 结构化摘要构建与截断 + 注入指南种子")
        dspy_training_data = self._prepare_training_data(training_data, seed_guideline=seed_guideline)
        logger.info(f"✅ 训练样本已准备: {len(dspy_training_data)} 条")
        
        # 创建DSPy程序
        program = StructuredMacroAnalysisModule()
        
        # 尝试设置指南到程序（若API不支持则忽略，已通过样本注入）
        try:
            if hasattr(program.analyzer, 'signature'):
                signature_obj = program.analyzer.signature
                if hasattr(signature_obj, 'instructions'):
                    signature_obj.instructions = seed_guideline
                    logger.info("🧠 指南种子已设置到程序签名.instructions")
                else:
                    # 回退：将指南作为签名文档字符串，兼容不同DSPy版本
                    try:
                        signature_obj.__doc__ = (signature_obj.__doc__ or "") + "\n\n" + seed_guideline
                        logger.info("🧠 指南种子已写入签名文档字符串")
                    except Exception:
                        logger.info("ℹ️ 签名不支持文档写入，跳过注入（已通过样本注入）")
            else:
                logger.info("ℹ️ analyzer无signature属性，跳过注入（已通过样本注入）")
        except Exception as e:
            logger.info(f"ℹ️ 指南种子设置到签名失败（已通过样本注入覆盖）：{e}")
        
        # 根据策略选择优化器
        if self.optimization_strategy == "bootstrap":
            teleprompter = self._create_bootstrap_optimizer()
        elif self.optimization_strategy == "random_search":
            teleprompter = self._create_random_search_optimizer()
        elif self.optimization_strategy == "mipro":
            teleprompter = self._create_mipro_optimizer()
        elif self.optimization_strategy == "combined":
            teleprompter = self._create_combined_optimizer()
        else:
            raise ValueError(f"不支持的优化策略: {self.optimization_strategy}")
        
        # 执行优化（自适应compile签名）
        logger.info(f"🔧 执行DSPy优化编译 -> teleprompter.compile(program, trainset)")
        optimized_program = self._compile_teleprompter(teleprompter, program, dspy_training_data)
        logger.info("✅ 编译完成，准备提取优化后的指南")
        
        # 提取优化后的提示词
        optimized_prompt = self._extract_optimized_prompt(optimized_program)
        logger.info(f"📝 优化后指南长度: {len(optimized_prompt)} 字符")
        
        # 变量无关模式：仅记录提示词校验信息，不强制修复
        validation = self.validator.validate_prompt(optimized_prompt)
        if self.guideline_mode == "variable_free":
            logger.info(f"ℹ️ variable_free 模式：仅记录提示词变量校验 完整率={validation['completion_rate']:.2f}")
        else:
            if not validation["is_valid"]:
                logger.warning(f"⚠️ 优化后提示词缺失变量: {validation['missing_required']}，自动修复")
                optimized_prompt = self.validator.repair_prompt(optimized_prompt, DEFAULT_PROMPT)
        
        # 评估优化结果
        logger.info("📊 评估优化后指南 -> 生成报告并混合评分")
        best_score = await self._evaluate_optimized_prompt(optimized_prompt, training_data)
        
        logger.info(f"✅ DSPy优化完成 | 最佳分数: {best_score:.3f} | 指南长度: {len(optimized_prompt)} 字符")
        
        return optimized_prompt, best_score

    def _compile_teleprompter(self, tele, program, trainset):
        """兼容不同DSPy版本的 compile 调用方式。
        优先使用 compile(program, trainset=...)，不支持则尝试仅传 program，必要时重建或设置属性。
        """
        try:
            compile_fn = getattr(tele, 'compile')
            sig = inspect.signature(compile_fn)
            params = sig.parameters
            # 1) 优先传入 trainset 作为关键字参数
            if 'trainset' in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return tele.compile(program, trainset=trainset)
            # 2) 不支持trainset，尝试只传 program
            try:
                return tele.compile(program)
            except TypeError:
                # 3) 重建 teleprompter 并在构造中传入 trainset（若构造器支持）
                try:
                    ctor = tele.__class__
                    ctor_sig = inspect.signature(ctor)
                    ctor_params = ctor_sig.parameters
                    ctor_kwargs = {}
                    # 尝试从旧实例复制可见配置
                    for name in ctor_params:
                        if name == 'self':
                            continue
                        if hasattr(tele, name):
                            ctor_kwargs[name] = getattr(tele, name)
                    # 支持时加入 trainset 参数名称的猜测
                    for key in ('trainset', 'train_set', 'dataset', 'data'):
                        if key in ctor_params:
                            ctor_kwargs[key] = trainset
                            break
                    new_tele = ctor(**ctor_kwargs)
                    try:
                        return new_tele.compile(program)
                    except TypeError:
                        pass
                except Exception:
                    pass
                # 4) 最后兜底：设置属性后仅传 program
                try:
                    setattr(tele, 'trainset', trainset)
                except Exception:
                    pass
                return tele.compile(program)
        except Exception as e:
            logger.warning(f"⚠️ teleprompter.compile 自适应失败，回退基础优化器: {e}")
            fallback = dspy.teleprompt.BootstrapFewShot(
                metric=self._evaluation_metric,
                max_bootstrapped_demos=5,
                max_labeled_demos=5
            )
            return fallback.compile(program, trainset=trainset)

    def _create_bootstrap_optimizer(self):
        """创建BootstrapFewShot优化器"""
        return dspy.teleprompt.BootstrapFewShot(
            metric=self._evaluation_metric,
            max_bootstrapped_demos=5,
            max_labeled_demos=5
        )
    
    def _create_random_search_optimizer(self):
        """创建BootstrapFewShotWithRandomSearch优化器（自适配不同DSPy版本）"""
        Tele = getattr(dspy.teleprompt, 'BootstrapFewShotWithRandomSearch', None)
        if Tele is None:
            # 回退到基础BootstrapFewShot
            return dspy.teleprompt.BootstrapFewShot(
                metric=self._evaluation_metric,
                max_bootstrapped_demos=1,
                max_labeled_demos=1
            )
        try:
            sig = inspect.signature(Tele)
            params = sig.parameters
            kwargs = {
                'metric': self._evaluation_metric,
                'max_bootstrapped_demos': 5,
                'max_labeled_demos': 5,
            }
            # 仅在目标版本支持时才传入这些参数
            if 'num_candidates' in params:
                kwargs['num_candidates'] = 10
            if 'num_threads' in params:
                kwargs['num_threads'] = 4
            if 'num_trials' in params:
                kwargs['num_trials'] = 10
            return Tele(**kwargs)
        except Exception as e:
            logger.warning(f"⚠️ RandomSearch优化器参数不兼容，回退基础配置: {e}")
            return dspy.teleprompt.BootstrapFewShot(
                metric=self._evaluation_metric,
                max_bootstrapped_demos=5,
                max_labeled_demos=5
            )
    
    def _create_mipro_optimizer(self):
        """创建MIPROv2优化器（自适配不同DSPy版本）"""
        MIPRO = getattr(dspy, 'MIPROv2', None)
        if MIPRO is None:
            logger.warning("⚠️ 未找到 MIPROv2，回退到 BootstrapFewShot")
            return dspy.teleprompt.BootstrapFewShot(
                metric=self._evaluation_metric,
                max_bootstrapped_demos=5,
                max_labeled_demos=5
            )
        try:
            sig = inspect.signature(MIPRO)
            params = sig.parameters
            kwargs = {
                'metric': self._evaluation_metric,
                'max_bootstrapped_demos': 5,
                'max_labeled_demos': 5,
            }
            # 根据可用参数进行设置
            if 'num_candidate_programs' in params:
                kwargs['num_candidate_programs'] = 10
            if 'num_programs' in params:
                kwargs['num_programs'] = 10
            if 'num_threads' in params:
                kwargs['num_threads'] = 4
            if 'num_trials' in params:
                kwargs['num_trials'] = 10
            # 禁用交互式确认，避免在自动化环境中等待用户输入
            if 'requires_permission_to_run' in params:
                kwargs['requires_permission_to_run'] = False
            return MIPRO(**kwargs)
        except Exception as e:
            logger.warning(f"⚠️ MIPROv2参数不兼容，回退基础配置: {e}")
            return dspy.teleprompt.BootstrapFewShot(
                metric=self._evaluation_metric,
                max_bootstrapped_demos=5,
                max_labeled_demos=5
            )
    
    def _create_combined_optimizer(self):
        """创建组合优化器：先随机搜索，再MIPRO优化（自适配）"""
        logger.info("🔄 使用组合优化策略：随机搜索 + MIPROv2")
        
        random_search = self._create_random_search_optimizer()
        mipro = self._create_mipro_optimizer()
        owner = self
        
        class CombinedOptimizer:
            def __init__(self, owner, random_search, mipro):
                self.owner = owner
                self.random_search = random_search
                self.mipro = mipro
            
            def compile(self, program, trainset=None):
                logger.info("🔍 第一阶段：随机搜索优化...")
                intermediate_program = self.owner._compile_teleprompter(self.random_search, program, trainset)
                logger.info("🎯 第二阶段：MIPROv2优化...")
                final_program = self.owner._compile_teleprompter(self.mipro, intermediate_program, trainset)
                return final_program
        
        return CombinedOptimizer(owner, random_search, mipro)

    def _prepare_training_data(self, training_data: List[Dict[str, Any]], seed_guideline: Optional[str] = None) -> List[dspy.Example]:
        """准备DSPy训练数据"""
        dspy_examples = []
        kept_keys_preview: List[str] = []
        for i, data in enumerate(training_data):
            input_data = data.get('input_data', {})
            input_text = self._format_input_data(input_data)
            # 将指南种子与输入摘要一起提供给DSPy，作为生成macro_analysis的依据
            if seed_guideline:
                input_text = (
                    "[GUIDELINE]\n" + seed_guideline + "\n\n" +
                    "[INPUT]\n" + input_text
                )
            template_text = data.get('template', '')
            example = dspy.Example(
                input_data=input_text,
                macro_analysis=template_text
            ).with_inputs("input_data")
            dspy_examples.append(example)
            if i == 0:
                kept_keys_preview = list(input_data.keys())
        logger.info(f"   · 训练样本输入字段: {kept_keys_preview}")
        logger.info(f"   · 每字段截断: 文本200字/结构150字（约）")
        return dspy_examples

    def _format_input_data(self, input_data: Dict[str, Any]) -> str:
        formatted_parts = []
        for key, value in input_data.items():
            if isinstance(value, str) and value.strip():
                formatted_parts.append(f"{key}: {value[:200]}...")
            elif isinstance(value, (dict, list)):
                formatted_parts.append(f"{key}: {str(value)[:150]}...")
        return "\n\n".join(formatted_parts)
    
    def _extract_optimized_prompt(self, optimized_program) -> str:
        """从优化后的程序中提取提示词；在 variable_free 模式下不做变量修复与追加。"""
        try:
            if hasattr(optimized_program, 'analyzer') and hasattr(optimized_program.analyzer, 'signature'):
                signature = optimized_program.analyzer.signature
                if hasattr(signature, 'instructions') and signature.instructions:
                    extracted = signature.instructions
                else:
                    extracted = self.last_seed_guideline or DEFAULT_PROMPT
            else:
                extracted = self.last_seed_guideline or DEFAULT_PROMPT
            
            if self.guideline_mode == "variable_free":
                # 指南模式：不做变量修复与must-have追加
                return extracted
            
            # templated模式：按原有逻辑做变量修复与追加
            validation = self.validator.validate_prompt(extracted)
            if not validation["is_valid"]:
                logger.warning(f"⚠️ 提取的提示词缺失变量: {validation['missing_required']}，与默认模板合并")
                extracted = self.validator.repair_prompt(extracted, DEFAULT_PROMPT)
            must_have_vars = [
                "{company_name}", "{company_agent}", "{financial_agent}", "{industry_agent}",
                "{market_agent}", "{policy_agent}", "{regional_agent}", "{supply_chain_agent}"
            ]
            for var in must_have_vars:
                if var not in extracted:
                    extracted += f"\n{var}"
            return extracted
        except Exception as e:
            logger.error(f"❌ 提取优化后提示词失败: {e}")
            return self.last_seed_guideline or DEFAULT_PROMPT
    
    async def _evaluate_optimized_prompt(self, optimized_prompt: str, 
                                       training_data: List[Dict[str, Any]]) -> float:
        """评估优化后的提示词"""
        try:
            scores = []
            for data in training_data:
                input_data = data.get('input_data', {})
                generated_text = await self._generate_with_prompt(optimized_prompt, input_data)
                template_text = data.get('template', '')
                evaluation_result = self.dspy_evaluator.evaluate_hybrid(
                    generated_text, template_text
                )
                scores.append(evaluation_result['total_score'])
            return np.mean(scores) if scores else 0.5
        except Exception as e:
            logger.error(f"❌ 评估优化后提示词失败: {e}")
            return 0.5

    async def _generate_with_prompt(self, prompt: str, input_data: Dict[str, Any]) -> str:
        """使用提示词生成文本"""
        try:
            full_prompt = self._format_full_prompt(prompt, input_data)
            
            # 调用LLM生成
            if hasattr(self.llm_client, 'generate'):
                return await self.llm_client.generate(full_prompt)
            elif hasattr(self.llm_client, 'generate_text'):
                return await self.llm_client.generate_text(full_prompt)
            else:
                return "无法生成文本：LLM客户端不支持"
        except Exception as e:
            logger.error(f"❌ 使用提示词生成文本失败: {e}")
            return f"生成失败: {e}"

    def _format_full_prompt(self, prompt: str, input_data: Dict[str, Any]) -> str:
        # 结构化拼接输入数据，确保与上层写作指导对齐
        structured_context = self._build_structured_context(input_data)
        full_prompt = (
            f"{prompt}\n\n"
            f"【资料包-结构化摘要】\n{structured_context}\n\n"
            f"请严格遵循上述写作指导：先结论后论证，量化与对比优先，给出清晰投资判断与至少两条风险。"
        )
        validation = self.validator.validate_prompt(prompt)
        logger.info(f"ℹ️ 生成前提示词模式={self.guideline_mode}，变量完整率={validation['completion_rate']:.2f}")
        return full_prompt

    def _build_structured_context(self, input_data: Dict[str, Any]) -> str:
        """根据指导维度，结构化组织各Agent输入，便于模型按要求取材。"""
        def take(key: str, limit: int = 800) -> str:
            val = input_data.get(key, "")
            if isinstance(val, str):
                return val.strip()[:limit] + ("..." if len(val) > limit else "")
            return str(val)[:limit]
        lines: List[str] = []
        # 核心元信息
        company_name = input_data.get("company_name")
        if company_name:
            lines.append(f"公司名称：{company_name}")
        # 维度映射
        sections = [
            ("行业变化对公司影响", ["industry_agent"]),
            ("政策导向及约束", ["policy_agent"]),
            ("区域联动与要素禀赋", ["regional_agent"]),
            ("供应链传导与瓶颈", ["supply_chain_agent"]),
            ("公司基本面摘要", ["company_agent"]),
            ("财务要点与质量", ["financial_agent"]),
            ("市场地位与竞争格局", ["market_agent"]),
            ("风险要点", ["risk_analysis"]),
        ]
        for title, keys in sections:
            parts = []
            for k in keys:
                content = take(k)
                if content:
                    parts.append(content)
            if parts:
                lines.append(f"\n【{title}】\n" + "\n".join(parts))
        # 若仍为空，则退回简要摘要
        if len(lines) <= 1:
            fallback = []
            for k, v in input_data.items():
                if isinstance(v, str) and v.strip():
                    fallback.append(f"{k}: {v[:500]}...")
            if fallback:
                lines.append("\n".join(fallback))
        return "\n".join(lines)
