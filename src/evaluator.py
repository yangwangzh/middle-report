"""
中观分析评估器

用于评估中观分析报告的质量，从多个维度进行评分。
"""

import re
import numpy as np
from typing import Dict, Any, List
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class MacroAnalysisEvaluator:
    """
    中观分析评估器
    从系统性思维、多维度整合、投资洞察和跨行业视角等维度评估中观分析报告质量。
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        初始化评估器
        
        Args:
            model_name: 用于文本嵌入的预训练模型名称
        """
        self.model = SentenceTransformer(model_name)
        self.evaluation_metrics = {
            'systemic_thinking': self.evaluate_systemic_thinking,
            'multi_dimensional_integration': self.evaluate_multi_dimensional_integration,
            'investment_insight': self.evaluate_investment_insight,
            'cross_industry_perspective': self.evaluate_cross_industry_perspective,
            'structure_completeness': self.evaluate_structure_completeness,
            'risk_coverage': self.evaluate_risk_coverage,
            'template_similarity': self.evaluate_template_similarity,
        }
        self.weights = {
            'systemic_thinking': 0.10,
            'multi_dimensional_integration': 0.08,
            'investment_insight': 0.08,
            'cross_industry_perspective': 0.06,
            'structure_completeness': 0.04,
            'risk_coverage': 0.04,
            'template_similarity': 0.60,
        }

    def evaluate(self, generated_report: str, template_report: str) -> Dict[str, float]:
        """
        评估生成的报告
        
        Args:
            generated_report: 生成的中观分析报告
            template_report: 模板报告，作为评估基准
        
        Returns:
            各评估维度的得分字典
        """
        scores = {}
        for metric_name, metric_func in self.evaluation_metrics.items():
            score = metric_func(generated_report, template_report)
            scores[metric_name] = score
        
        # 计算综合得分（按key对齐）
        total_score = sum(scores.get(k, 0.0) * self.weights[k] for k in self.weights)
        scores['total_score'] = total_score
        
        return scores

    def evaluate_batch(self, generated_reports: List[str], template_reports: List[str]) -> List[Dict[str, float]]:
        """
        批量评估报告
        
        Args:
            generated_reports: 批量生成的报告
            template_reports: 批量模板报告
        
        Returns:
            批量评估结果
        """
        return [self.evaluate(gen, temp) for gen, temp in zip(generated_reports, template_reports)]

    def evaluate_systemic_thinking(self, generated: str, template: str) -> float:
        """
        评估系统性思维
        检查是否体现了从产业链到公司到跨领域的系统性分析
        """
        # 提取关键段落
        gen_paragraphs = self._extract_paragraphs(generated)
        temp_paragraphs = self._extract_paragraphs(template)
        
        # 检查系统性思维关键词
        systemic_keywords = ['产业链', '一体化', '上下游', '系统性', '整体', '布局']
        gen_score = sum(1 for p in gen_paragraphs if any(k in p for k in systemic_keywords))
        temp_score = sum(1 for p in temp_paragraphs if any(k in p for k in systemic_keywords))
        
        return min(gen_score / max(temp_score, 1), 1.0)

    def evaluate_multi_dimensional_integration(self, generated: str, template: str) -> float:
        """
        评估多维度整合
        检查是否整合了技术、产能、市场、政策等多个维度
        """
        dimensions = {
            '技术': ['技术', '创新', '研发', '专利'],
            '产能': ['产能', '产量', '生产', '制造'],
            '市场': ['市场', '需求', '销售', '客户'],
            '政策': ['政策', '监管', '法规', '政府']
        }
        
        gen_coverage = sum(1 for dim, keywords in dimensions.items() 
                         if any(any(k in generated for k in kw) for kw in keywords))
        temp_coverage = sum(1 for dim, keywords in dimensions.items() 
                          if any(any(k in template for k in kw) for kw in keywords))
        
        return min(gen_coverage / max(temp_coverage, 1), 1.0)

    def evaluate_investment_insight(self, generated: str, template: str) -> float:
        """
        评估投资洞察
        检查是否基于系统性分析提供了投资价值判断
        """
        investment_keywords = ['投资', '价值', '潜力', '回报', '增长', '前景']
        gen_insight = sum(1 for k in investment_keywords if k in generated)
        temp_insight = sum(1 for k in investment_keywords if k in template)
        
        # 语义相似度
        gen_sentences = [s for s in generated.split('。') if any(k in s for k in investment_keywords)]
        temp_sentences = [s for s in template.split('。') if any(k in s for k in investment_keywords)]
        
        if not gen_sentences or not temp_sentences:
            return min(gen_insight / max(temp_insight, 1), 1.0)
        
        gen_emb = self.model.encode(gen_sentences)
        temp_emb = self.model.encode(temp_sentences)
        sim_matrix = cosine_similarity(gen_emb, temp_emb)
        max_sim = np.max(sim_matrix, axis=1).mean() if sim_matrix.size > 0 else 0
        
        return (min(gen_insight / max(temp_insight, 1), 1.0) + max_sim) / 2

    def evaluate_cross_industry_perspective(self, generated: str, template: str) -> float:
        """
        评估跨行业视角
        检查是否分析了相关行业的影响和机会
        """
        cross_industry_keywords = ['跨行业', '相关行业', '下游', '上游', '关联', '影响']
        gen_perspective = sum(1 for k in cross_industry_keywords if k in generated)
        temp_perspective = sum(1 for k in cross_industry_keywords if k in template)
        
        return min(gen_perspective / max(temp_perspective, 1), 1.0)

    def _extract_paragraphs(self, text: str) -> List[str]:
        """提取文本中的段落"""
        return re.split(r'\n\s*\n', text.strip())

    def analyze_improvement_areas(self, scores: Dict[str, float]) -> Dict[str, bool]:
        """
        分析需要改进的领域
        
        Args:
            scores: 评估得分
        
        Returns:
            需要改进的领域字典
        """
        threshold = 0.7
        return {k: v < threshold for k, v in scores.items() if k != 'total_score'}
    def evaluate_structure_completeness(self, generated: str, template: str) -> float:
        """评估结构完整性：是否包含应有要素块"""
        required = [
            ['产业链', '一体化', '上下游'],
            ['公司', '优势', '产能'],
            ['跨行业', '关联', '下游', '上游'],
            ['前景', '建议', '预测', '展望'],
            ['风险', '波动', '监管', '价格', '安全'],
        ]
        def covered(block_keywords: list, text: str) -> bool:
            return any(k in text for k in block_keywords)
        hits = sum(1 for block in required if covered(block, generated))
        return hits / len(required)
    def evaluate_risk_coverage(self, generated: str, template: str) -> float:
        """评估风险覆盖度：风险关键词覆盖比例"""
        risk_keywords = ['风险', '波动', '监管', '价格', '产能', '环保', '事故', '汇率', '原材料']
        covered = sum(1 for k in risk_keywords if k in generated)
        return covered / len(risk_keywords)

    def _char_ngrams(self, text: str, n: int = 2) -> set:
        """生成字符n-gram集合（去空白），用于更苛刻的词形相似度衡量"""
        chars = [c for c in (text or '') if not c.isspace()]
        if len(chars) < n:
            return set()
        return {''.join(chars[i:i + n]) for i in range(len(chars) - n + 1)}

    def _jaccard(self, a: set, b: set) -> float:
        """Jaccard 相似度"""
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0

    def evaluate_template_similarity(self, generated: str, template: str) -> float:
        """更苛刻的模板相似度：语义相似×结构/长度一致性×字形相似"""
        # 1) 语义相似（SentenceTransformer 余弦），并进行阈值重映射以收紧分布
        gen_emb = self.model.encode([generated or ''], normalize_embeddings=True)
        temp_emb = self.model.encode([template or ''], normalize_embeddings=True)
        cosine_sim = float(cosine_similarity(gen_emb, temp_emb)[0][0])
        strict_cosine = max(0.0, min(1.0, (cosine_sim - 0.6) / 0.4))  # 0.6以下视为0分，1.0对应1分

        # 2) 字符n-gram Jaccard（强化措辞/用词一致性约束）
        jaccard = self._jaccard(self._char_ngrams(generated, 2), self._char_ngrams(template, 2))

        # 3) 结构与长度一致性惩罚
        # 结构：复用结构完整性评估作为生成文本结构覆盖率；以模板结构覆盖作为基线
        gen_struct = self.evaluate_structure_completeness(generated, template)
        temp_struct = self.evaluate_structure_completeness(template, template)
        base_struct = max(temp_struct, 1e-6)
        structure_penalty = max(0.5, min(1.0, gen_struct / base_struct))
        # 长度：偏离越大惩罚越重（上下20%基本不罚，超过则线性降至0.5下限）
        lg = max(len(generated or ''), 1)
        lt = max(len(template or ''), 1)
        length_ratio = lg / lt
        length_penalty = max(0.5, 1.0 - 0.8 * abs(length_ratio - 1.0))

        # 4) 综合：语义为主，字形为辅，再乘以一致性惩罚，最后裁剪到[0,1]
        combined = 0.7 * strict_cosine + 0.3 * jaccard
        final_score = combined * min(structure_penalty, length_penalty)
        return max(0.0, min(1.0, float(final_score)))
 
