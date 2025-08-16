"""
适配DSPy的增强型评估器

结合传统评估器和DSPy的评估能力，提供更智能的报告质量评估。
"""

import logging
import numpy as np
from typing import Dict, List, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity

try:
    import dspy
    from dspy import Example
    DSPY_AVAILABLE = True
except ImportError:
    DSPY_AVAILABLE = False

try:
    from .evaluator import MacroAnalysisEvaluator
except ImportError:
    from evaluator import MacroAnalysisEvaluator

logger = logging.getLogger(__name__)


class QualityAssessmentSignature(dspy.Signature):
    """
    质量评估的DSPy签名
    定义报告质量评估的结构化接口
    """
    generated_report = dspy.InputField(desc="生成的中观分析报告")
    template_report = dspy.InputField(desc="标准模板报告")
    evaluation_criteria = dspy.InputField(desc="评估标准和维度")
    
    # 按照DSPy期望的顺序定义输出字段
    reasoning = dspy.OutputField(desc="评估推理过程，解释评分依据")
    quality_scores = dspy.OutputField(desc="各维度质量评分，JSON格式：{systemic_thinking: 0.8, multi_dimensional_integration: 0.9, ...}")
    improvement_suggestions = dspy.OutputField(desc="具体的改进建议列表")
    overall_assessment = dspy.OutputField(desc="总体质量评估和建议")


class IntelligentQualityAssessment(dspy.Module):
    """
    智能质量评估模块
    使用DSPy的推理能力进行深度质量评估
    """
    
    def __init__(self):
        super().__init__()
        self.assess_quality = dspy.ChainOfThought(QualityAssessmentSignature)
    
    def forward(self, generated_report: str, template_report: str) -> dspy.Prediction:
        """
        执行智能质量评估
        
        Args:
            generated_report: 生成的报告
            template_report: 模板报告
        
        Returns:
            评估结果
        """
        evaluation_criteria = """
        请从以下7个维度评估报告质量（0-1分制）：
        
        1. systemic_thinking: 系统性思维 - 是否体现从产业链到公司到跨领域的系统性分析
        2. multi_dimensional_integration: 多维度整合 - 是否整合了技术、产能、市场、政策等多维度信息
        3. investment_insight: 投资洞察 - 是否提供了基于系统性分析的投资价值判断
        4. cross_industry_perspective: 跨行业视角 - 是否包含跨行业的影响和机会分析
        5. structure_completeness: 结构完整性 - 是否包含所有必要的分析要素
        6. risk_coverage: 风险覆盖度 - 是否充分识别和分析了相关风险
        7. template_similarity: 模板相似度 - 与标准模板的相似程度
        
        评估要求：
        - 对比生成报告与模板报告的质量差异
        - 识别具体的优势和不足
        - 提供可操作的改进建议
        - 给出各维度的具体分数（保留2位小数）
        
        输出格式（务必严格遵守）：
        - 仅输出一个严格有效的 JSON 对象，不要使用 Markdown 代码块、不要添加任何额外文本
        - JSON 字段顺序与名称必须为：reasoning, quality_scores, improvement_suggestions, overall_assessment
        - quality_scores 必须是一个对象，包含以下7个键，取值范围为[0,1]：
          systemic_thinking, multi_dimensional_integration, investment_insight, cross_industry_perspective, structure_completeness, risk_coverage, template_similarity
        - improvement_suggestions 为字符串数组
        - 示例（请勿输出省略号，请输出真实分数）：
          {"reasoning": "...", "quality_scores": {"systemic_thinking": 0.80, "multi_dimensional_integration": 0.75, "investment_insight": 0.72, "cross_industry_perspective": 0.70, "structure_completeness": 0.68, "risk_coverage": 0.66, "template_similarity": 0.90}, "improvement_suggestions": ["..."], "overall_assessment": "..."}

        【长度与格式约束】
        仅输出一个严格 JSON 对象；不得出现 Markdown 代码块或额外文字
        让评估输出不要用围栏：在评估提示里明确“仅输出一个 JSON 对象，禁止使用 ``` … ```，输出必须从 { 开始到 } 结束，且为单行”。
        - reasoning 最多 200 字；其余字段合计不超过 800 字；如可能超长，需主动压缩为要点。
        """
        
        return self.assess_quality(
            generated_report=generated_report,
            template_report=template_report,
            evaluation_criteria=evaluation_criteria
        )


class DSPyEnhancedEvaluator(MacroAnalysisEvaluator):
    """
    DSPy增强型评估器
    结合传统评估方法和DSPy智能评估
    """
    
    def __init__(self, llm_client=None, use_dspy=True):
        """
        初始化增强型评估器
        
        Args:
            llm_client: LLM客户端
            use_dspy: 是否使用DSPy增强功能
        """
        super().__init__()
        
        self.llm_client = llm_client
        self.use_dspy = use_dspy and DSPY_AVAILABLE
        self.dspy_module = None
        
        if self.use_dspy:
            try:
                # 配置DSPy
                self._configure_dspy_lm()
                
                # 初始化智能评估模块
                self.dspy_module = IntelligentQualityAssessment()
                
                logger.info("✅ DSPy增强型评估器初始化成功")
            except Exception as e:
                logger.error(f"❌ DSPy增强型评估器初始化失败: {e}")
                self.use_dspy = False
        
        if not self.use_dspy:
            logger.info("📊 使用传统评估模式")
    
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
                logger.info(f"✅ 已配置DSPy标准接口 - DeepSeek (评估器)")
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
                logger.info(f"✅ 已配置DSPy标准接口 - OpenAI (评估器)")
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
                # 使用自定义LLM适配器（与dspy_optimizer.py中相同的逻辑，兼容 prompt/messages）
                class CustomDSPyLM(dspy.LM):
                    def __init__(self, llm_client):
                        self.llm_client = llm_client
                        super().__init__("custom-llm-evaluator")
                    
                    async def generate(self, prompt=None, messages=None, **kwargs):
                        # 兼容 DSPy 传入 messages 的情况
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
                        # 始终在独立后台线程与事件循环中运行，避免 "This event loop is already running"
                        import threading
                        import asyncio as _asyncio
                        import json as _json
                        result_holder = {'result': None}
                        error_holder = {'error': None}

                        def _worker():
                            try:
                                loop = _asyncio.new_event_loop()
                                _asyncio.set_event_loop(loop)
                                async def _task():
                                    return await self.generate(prompt=prompt, messages=messages, **kwargs)
                                res = loop.run_until_complete(_task())
                                # 返回原始LM输出，便于排查解析问题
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
                        parts = []
                        for m in messages or []:
                            role = m.get("role", "user")
                            content = m.get("content", "")
                            parts.append(f"[{role}] {content}")
                        return "\n".join(parts) or ""
                
                custom_lm = CustomDSPyLM(self.llm_client)
                dspy.configure(lm=custom_lm)
                logger.info("✅ 已配置自定义DSPy语言模型 (评估器)")
            else:
                # 使用默认配置（需要用户自行配置OpenAI等）
                logger.warning("⚠️  未提供LLM客户端，请确保已配置DSPy的默认语言模型")
        
        except Exception as e:
            logger.error(f"❌ 配置DSPy语言模型失败: {e}")
    
    async def evaluate_with_dspy(self, generated_report: str, template_report: str) -> Dict[str, Any]:
        """
        使用DSPy进行智能评估
        
        Args:
            generated_report: 生成的报告
            template_report: 模板报告
        
        Returns:
            DSPy评估结果
        """
        if not self.use_dspy or not self.dspy_module:
            logger.warning("⚠️  DSPy不可用，回退到传统评估")
            return self.evaluate(generated_report, template_report)
        
        try:
            logger.info("🧠 开始DSPy智能评估...")
            
            # 执行DSPy评估
            prediction = self.dspy_module(generated_report, template_report)
            # 解析评估结果（引入更苛刻的模板相似度后处理）
            result = self._parse_dspy_evaluation(prediction, generated_report, template_report)
            
            logger.info(f"✅ DSPy智能评估完成，总分: {result.get('total_score', 0):.3f}")
            
            return result
        
        except Exception as e:
            logger.error(f"❌ DSPy智能评估失败: {e}")
            # 回退到传统评估
            return self.evaluate(generated_report, template_report)
    
    def _evaluate_with_dspy_sync(self, generated_report: str, template_report: str) -> Dict[str, Any]:
        """
        同步版本的DSPy评估：在独立线程与事件循环中执行，避免 "This event loop is already running"。
        """
        if not self.use_dspy or not self.dspy_module:
            logger.warning("⚠️  DSPy不可用，回退到传统评估")
            return self.evaluate(generated_report, template_report)

        try:
            import threading
            import asyncio as _asyncio

            result_holder: Dict[str, Any] = {}
            error_holder: Dict[str, Exception] = {}

            def _worker():
                try:
                    loop = _asyncio.new_event_loop()
                    _asyncio.set_event_loop(loop)
                    async def _task():
                        return await self.evaluate_with_dspy(generated_report, template_report)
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

            if 'error' in error_holder:
                raise error_holder['error']
            return result_holder.get('result', self.evaluate(generated_report, template_report))

        except Exception as e:
            logger.error(f"❌ 同步版本的DSPy智能评估失败: {e}")
            return self.evaluate(generated_report, template_report)
    
    def _parse_dspy_evaluation(self, prediction: dspy.Prediction, generated_report: str, template_report: str) -> Dict[str, Any]:
        """
        解析DSPy评估结果
        
        Args:
            prediction: DSPy预测结果
        
        Returns:
            标准化的评估结果字典
        """
        try:
            import json
            import re
            
            logger.debug(f"Prediction对象结构: {dir(prediction)}")
            logger.debug(f"Prediction.quality_scores: {getattr(prediction, 'quality_scores', '无此字段')}")

            # 提取质量分数
            quality_scores_text = prediction.quality_scores if hasattr(prediction, 'quality_scores') else "{}"
            
            # 尝试解析JSON格式的分数
            try:
                # 清理文本，提取JSON部分
                json_match = re.search(r'\{[^}]+\}', quality_scores_text)
                if json_match:
                    quality_scores = json.loads(json_match.group())
                else:
                    # 如果没有找到JSON，尝试解析文本格式
                    quality_scores = self._parse_text_scores(quality_scores_text)
            except (json.JSONDecodeError, AttributeError):
                # JSON解析失败，使用文本解析
                quality_scores = self._parse_text_scores(quality_scores_text)
            
            # 确保所有必需的评估维度都存在
            default_scores = {
                'systemic_thinking': 0.5,
                'multi_dimensional_integration': 0.5,
                'investment_insight': 0.5,
                'cross_industry_perspective': 0.5,
                'structure_completeness': 0.5,
                'risk_coverage': 0.5,
                'template_similarity': 0.5
            }
            
            # 合并分数，优先使用DSPy的结果
            final_scores = default_scores.copy()
            for key, value in quality_scores.items():
                if isinstance(value, (int, float)) and 0 <= value <= 1:
                    final_scores[key] = float(value)
            
            # 使用更苛刻的模板相似度：与LM给分取更低者，确保严格
            try:
                strict_ts = self.evaluate_template_similarity(generated_report, template_report)
                lm_ts = final_scores.get('template_similarity', strict_ts)
                final_scores['template_similarity'] = min(lm_ts, strict_ts)
            except Exception:
                # 如果严格相似度计算失败，保留LM分数
                pass
            
            # 计算总分
            weights = {
                'systemic_thinking': 0.10,
                'multi_dimensional_integration': 0.08,
                'investment_insight': 0.08,
                'cross_industry_perspective': 0.06,
                'structure_completeness': 0.04,
                'risk_coverage': 0.04,
                'template_similarity': 0.60
            }
            
            total_score = sum(final_scores[key] * weights[key] for key in weights)
            final_scores['total_score'] = total_score
            
            # 添加改进建议
            improvement_suggestions = []
            if hasattr(prediction, 'improvement_suggestions'):
                suggestions_text = prediction.improvement_suggestions
                # 简单解析建议列表
                if isinstance(suggestions_text, str):
                    suggestions = [s.strip() for s in suggestions_text.split('\n') if s.strip()]
                    improvement_suggestions.extend(suggestions)
            
            # 添加总体评估
            overall_assessment = ""
            if hasattr(prediction, 'overall_assessment'):
                overall_assessment = prediction.overall_assessment
            
            result = final_scores.copy()
            result.update({
                'improvement_suggestions': improvement_suggestions,
                'overall_assessment': overall_assessment,
                'evaluation_method': 'dspy_enhanced'
            })
            
            return result
        
        except Exception as e:
            logger.error(f"❌ 解析DSPy评估结果失败: {e}")
            # 回退到默认分数
            return {
                'systemic_thinking': 0.5,
                'multi_dimensional_integration': 0.5,
                'investment_insight': 0.5,
                'cross_industry_perspective': 0.5,
                'structure_completeness': 0.5,
                'risk_coverage': 0.5,
                'template_similarity': 0.5,
                'total_score': 0.5,
                'evaluation_method': 'fallback'
            }
    
    def _parse_text_scores(self, text: str) -> Dict[str, float]:
        """
        从文本中解析评分
        
        Args:
            text: 包含评分的文本
        
        Returns:
            评分字典
        """
        import re
        
        scores = {}
        
        # 定义评估维度的模式
        patterns = {
            'systemic_thinking': r'systemic_thinking[:\s]*([0-9]*\.?[0-9]+)',
            'multi_dimensional_integration': r'multi_dimensional_integration[:\s]*([0-9]*\.?[0-9]+)',
            'investment_insight': r'investment_insight[:\s]*([0-9]*\.?[0-9]+)',
            'cross_industry_perspective': r'cross_industry_perspective[:\s]*([0-9]*\.?[0-9]+)',
            'structure_completeness': r'structure_completeness[:\s]*([0-9]*\.?[0-9]+)',
            'risk_coverage': r'risk_coverage[:\s]*([0-9]*\.?[0-9]+)',
            'template_similarity': r'template_similarity[:\s]*([0-9]*\.?[0-9]+)'
        }
        
        for dimension, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    score = float(match.group(1))
                    # 确保分数在合理范围内
                    if score > 1:
                        score = score / 10  # 可能是10分制，转换为1分制
                    scores[dimension] = max(0, min(1, score))
                except ValueError:
                    continue
        
        return scores
    
    def evaluate_hybrid(self, generated_report: str, template_report: str) -> Dict[str, Any]:
        """
        混合评估：结合传统评估和DSPy评估
        
        Args:
            generated_report: 生成的报告
            template_report: 模板报告
        
        Returns:
            混合评估结果
        """
        # 传统评估
        traditional_scores = self.evaluate(generated_report, template_report)
        
        if not self.use_dspy:
            traditional_scores['evaluation_method'] = 'traditional_only'
            return traditional_scores
        
        try:
            # DSPy评估 - 使用同步方式调用
            dspy_scores = self._evaluate_with_dspy_sync(generated_report, template_report)
            
            # 混合评分：传统评估权重0.6，DSPy评估权重0.4
            hybrid_scores = {}
            for key in traditional_scores:
                if key == 'total_score':
                    continue
                
                traditional_score = traditional_scores.get(key, 0.5)
                dspy_score = dspy_scores.get(key, 0.5)
                
                # 加权平均
                hybrid_scores[key] = 0.6 * traditional_score + 0.4 * dspy_score
            
            # 重新计算总分
            weights = {
                'systemic_thinking': 0.10,
                'multi_dimensional_integration': 0.08,
                'investment_insight': 0.08,
                'cross_industry_perspective': 0.06,
                'structure_completeness': 0.04,
                'risk_coverage': 0.04,
                'template_similarity': 0.60
            }
            
            total_score = sum(hybrid_scores[key] * weights[key] for key in weights if key in hybrid_scores)
            hybrid_scores['total_score'] = total_score
            
            # 添加评估方法标识
            hybrid_scores['evaluation_method'] = 'hybrid'
            hybrid_scores['traditional_scores'] = traditional_scores
            hybrid_scores['dspy_scores'] = dspy_scores
            
            # 添加DSPy的改进建议
            if 'improvement_suggestions' in dspy_scores:
                hybrid_scores['improvement_suggestions'] = dspy_scores['improvement_suggestions']
            
            logger.info(f"🔀 混合评估完成: 传统={traditional_scores['total_score']:.3f}, DSPy={dspy_scores.get('total_score', 0.5):.3f}, 混合={total_score:.3f}")
            
            return hybrid_scores
        
        except Exception as e:
            logger.error(f"❌ 混合评估失败: {e}")
            traditional_scores['evaluation_method'] = 'traditional_fallback'
            return traditional_scores
    
    def evaluate_batch_enhanced(self, generated_reports: List[str], template_reports: List[str]) -> List[Dict[str, Any]]:
        """
        增强型批量评估
        
        Args:
            generated_reports: 生成的报告列表
            template_reports: 模板报告列表
        
        Returns:
            批量评估结果
        """
        results = []
        
        for i, (gen_report, temp_report) in enumerate(zip(generated_reports, template_reports)):
            logger.info(f"📊 评估报告 {i+1}/{len(generated_reports)}")
            
            if self.use_dspy:
                # 使用混合评估
                result = self.evaluate_hybrid(gen_report, temp_report)
            else:
                # 使用传统评估
                result = self.evaluate(gen_report, temp_report)
            
            results.append(result)
        
        return results
    
    def get_evaluation_summary(self, evaluation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        获取评估结果摘要
        
        Args:
            evaluation_results: 评估结果列表
        
        Returns:
            评估摘要
        """
        if not evaluation_results:
            return {"error": "无评估结果"}
        
        # 计算各维度平均分
        dimensions = ['systemic_thinking', 'multi_dimensional_integration', 'investment_insight',
                     'cross_industry_perspective', 'structure_completeness', 'risk_coverage', 
                     'template_similarity', 'total_score']
        
        summary = {}
        
        for dim in dimensions:
            scores = [result.get(dim, 0) for result in evaluation_results if dim in result]
            if scores:
                summary[f'{dim}_mean'] = np.mean(scores)
                summary[f'{dim}_std'] = np.std(scores)
                summary[f'{dim}_min'] = np.min(scores)
                summary[f'{dim}_max'] = np.max(scores)
        
        # 评估方法统计
        methods = [result.get('evaluation_method', 'unknown') for result in evaluation_results]
        summary['evaluation_methods'] = {method: methods.count(method) for method in set(methods)}
        
        # 改进建议汇总
        all_suggestions = []
        for result in evaluation_results:
            if 'improvement_suggestions' in result:
                all_suggestions.extend(result['improvement_suggestions'])
        
        summary['common_suggestions'] = list(set(all_suggestions))
        summary['total_reports_evaluated'] = len(evaluation_results)
        
        return summary


async def test_dspy_evaluator():
    """测试DSPy增强型评估器"""
    print("🧪 测试DSPy增强型评估器")
    
    # 创建评估器
    evaluator = DSPyEnhancedEvaluator(use_dspy=DSPY_AVAILABLE)
    
    # 测试数据
    generated_report = """
    安徽广信农化中观分析：
    从产业链角度看，公司具备光气产业链优势，上游原料自供率高，中游农药产能领先，下游出口网络完善。
    财务状况方面，现金储备充沛，负债率合理，为未来发展提供支撑。
    投资建议：关注新品放量机会，注意环保政策风险。
    """
    
    template_report = """
    安徽广信农化投资要点：
    产业链优势显著，光气资源稀缺性构建护城河。
    财务健康稳定，现金流充裕支持扩张。
    建议关注行业周期回升和新产品投产。
    风险关注环保监管和价格竞争。
    """
    
    # 传统评估
    traditional_result = evaluator.evaluate(generated_report, template_report)
    print(f"📊 传统评估总分: {traditional_result['total_score']:.3f}")
    
    # 混合评估（如果DSPy可用）
    if DSPY_AVAILABLE:
        hybrid_result = evaluator.evaluate_hybrid(generated_report, template_report)
        print(f"🔀 混合评估总分: {hybrid_result['total_score']:.3f}")
        
        if 'improvement_suggestions' in hybrid_result:
            print(f"💡 改进建议: {len(hybrid_result['improvement_suggestions'])}条")
    
    print("✅ DSPy增强型评估器测试完成!")


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_dspy_evaluator())
