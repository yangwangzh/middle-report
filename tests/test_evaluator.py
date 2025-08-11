"""
中观分析评估器测试

测试中观分析评估器的功能，验证报告质量评估的各个维度。
"""

import pytest
import numpy as np
from typing import Dict, Any, List
from unittest.mock import Mock, patch

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluator import MacroAnalysisEvaluator
from test_data_loader import TestDataLoader


class TestMacroAnalysisEvaluator:
    """中观分析评估器测试类"""
    
    @pytest.fixture
    def evaluator(self):
        """创建评估器实例"""
        return MacroAnalysisEvaluator()
    
    @pytest.fixture
    def test_data_loader(self):
        """创建测试数据加载器"""
        return TestDataLoader()
    
    @pytest.fixture
    def sample_generated_report(self):
        """样本生成的报告"""
        return """
        安徽广信农化股份有限公司(603599)
        投资要点：
        
        产业链优势突出，成本护城河稳固：公司是国内领先的光气农药生产企业，拥有32万吨/年光气许可产能，
        形成了原料-中间体-农药产品的完整产业链条。光气资源稀缺性为公司构建了显著的成本优势，
        在行业竞争中具备核心竞争力。
        
        行业周期底部回升，新品放量在即：农药行业经历2023-2024年的价格下行周期后，
        2025年开始触底回升。公司新品噁草酮、茚虫威等将于2025年密集投产，
        预计贡献营收增量8-10亿元，为业绩增长提供新动能。
        
        财务状况稳健，现金储备充裕：公司拥有货币资金及金融资产合计86.85亿元，
        资产负债率仅32.23%，为未来扩张和并购提供充足资金支持。
        
        投资建议：短期关注农药价格反弹信号，中长期看好公司在光气产业链的稀缺价值。
        目标价14.45元，对应2025年PE 15倍，较现价有18%上涨空间。
        """
    
    @pytest.fixture
    def sample_template_report(self, test_data_loader):
        """样本模板报告"""
        return test_data_loader.get_template_report()
    
    def test_evaluator_initialization(self):
        """测试评估器初始化"""
        evaluator = MacroAnalysisEvaluator()
        
        assert evaluator.model is not None
        assert isinstance(evaluator.evaluation_metrics, dict)
        assert len(evaluator.evaluation_metrics) == 10  # 10个评估维度
        
        # 检查评估指标是否都存在
        expected_metrics = [
            'systemic_thinking', 'multi_dimensional_integration', 'investment_insight',
            'cross_industry_perspective', 'structure_completeness', 'content_accuracy',
            'logical_coherence', 'data_integration', 'risk_coverage', 'quantum_enhanced_features'
        ]
        
        for metric in expected_metrics:
            assert metric in evaluator.evaluation_metrics
    
    def test_comprehensive_evaluation(self, evaluator, sample_generated_report, sample_template_report):
        """测试综合评估功能"""
        scores = evaluator.evaluate(sample_generated_report, sample_template_report)
        
        assert isinstance(scores, dict)
        assert 'overall_score' in scores
        assert 'dimension_scores' in scores
        assert 'detailed_feedback' in scores
        
        # 检查总分
        overall_score = scores['overall_score']
        assert isinstance(overall_score, float)
        assert 0.0 <= overall_score <= 1.0
        
        # 检查各维度评分
        dimension_scores = scores['dimension_scores']
        assert len(dimension_scores) == 10
        for score in dimension_scores.values():
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0
    
    def test_systemic_thinking_evaluation(self, evaluator, sample_generated_report):
        """测试系统性思维评估"""
        score = evaluator.evaluate_systemic_thinking(sample_generated_report)
        
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        
        # 测试包含系统性思维关键词的报告应该得分更高
        systemic_report = """
        从产业链上下游角度分析，公司在整个农药产业链中占据关键位置。
        从宏观经济环境来看，农业政策支持为行业发展提供保障。
        从微观企业层面，公司具备完整的一体化优势。
        综合考虑多重因素的相互作用和影响。
        """
        
        systemic_score = evaluator.evaluate_systemic_thinking(systemic_report)
        
        # 系统性思维更强的报告应该得分更高
        assert systemic_score >= 0.3  # 至少有一定的系统性思维得分
    
    def test_multi_dimensional_integration_evaluation(self, evaluator, sample_generated_report):
        """测试多维度整合评估"""
        score = evaluator.evaluate_multi_dimensional_integration(sample_generated_report)
        
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        
        # 测试多维度整合
        multi_dim_report = """
        从技术维度看，公司掌握核心光气技术。
        从市场维度分析，农药需求持续增长。
        从政策维度考虑，环保要求提升行业门槛。
        从财务维度评估，公司资金实力雄厚。
        从竞争维度判断，公司具备差异化优势。
        """
        
        multi_dim_score = evaluator.evaluate_multi_dimensional_integration(multi_dim_report)
        assert multi_dim_score >= 0.4  # 多维度整合应该得到较高分数
    
    def test_investment_insight_evaluation(self, evaluator, sample_generated_report):
        """测试投资洞察评估"""
        score = evaluator.evaluate_investment_insight(sample_generated_report)
        
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        
        # 包含投资洞察的报告应该得分更高
        insight_report = """
        投资要点：基于深度分析，我们认为公司具备三大投资价值：
        1. 稀缺资源优势：光气许可产能全国领先，构建护城河
        2. 周期底部机遇：行业价格触底，率先受益于景气回升
        3. 成长空间广阔：新品投产带来业绩增量，估值修复可期
        风险提示：关注环保政策变化和原材料价格波动
        """
        
        insight_score = evaluator.evaluate_investment_insight(insight_report)
        assert insight_score >= 0.5  # 有明确投资洞察的报告应该得高分
    
    def test_structure_completeness_evaluation(self, evaluator):
        """测试结构完整性评估"""
        # 完整结构的报告
        complete_report = """
        公司名称(股票代码)
        投资要点：
        1. 产业链优势
        2. 行业趋势分析
        3. 财务状况评估
        4. 投资建议
        风险提示：
        """
        
        complete_score = evaluator.evaluate_structure_completeness(complete_report)
        
        # 不完整结构的报告
        incomplete_report = "简单的投资分析，没有明确结构"
        incomplete_score = evaluator.evaluate_structure_completeness(incomplete_report)
        
        assert complete_score > incomplete_score
        assert complete_score >= 0.6
        assert incomplete_score <= 0.4
    
    def test_content_accuracy_evaluation(self, evaluator):
        """测试内容准确性评估"""
        # 包含具体数据的准确报告
        accurate_report = """
        公司2024年营收46.43亿元，同比下滑20.88%。
        毛利率30.74%，净利率16.68%。
        光气产能32万吨/年，利用率21%。
        现金储备86.85亿元，资产负债率32.23%。
        """
        
        accurate_score = evaluator.evaluate_content_accuracy(accurate_report)
        
        # 模糊表述的报告
        vague_report = """
        公司业绩不错，盈利能力较强。
        现金比较充裕，负债水平合理。
        产能规模较大，利用率有待提升。
        """
        
        vague_score = evaluator.evaluate_content_accuracy(vague_report)
        
        assert accurate_score > vague_score
        assert accurate_score >= 0.5
    
    def test_logical_coherence_evaluation(self, evaluator):
        """测试逻辑连贯性评估"""
        # 逻辑连贯的报告
        coherent_report = """
        由于农药行业处于周期底部，产品价格持续下行，
        因此公司2024年营收和利润出现下滑。
        然而，公司凭借光气产业链优势，成本控制能力较强，
        毛利率下滑幅度有限。随着行业景气度回升，
        公司业绩有望迎来拐点。
        """
        
        coherent_score = evaluator.evaluate_logical_coherence(coherent_report)
        
        # 逻辑矛盾的报告
        contradictory_report = """
        公司业绩表现优异，营收大幅增长。
        但是由于行业竞争激烈，公司亏损严重。
        尽管面临挑战，公司盈利能力持续提升。
        """
        
        contradictory_score = evaluator.evaluate_logical_coherence(contradictory_report)
        
        assert coherent_score > contradictory_score
        assert coherent_score >= 0.6
    
    def test_data_integration_evaluation(self, evaluator):
        """测试数据整合评估"""
        # 数据整合度高的报告
        integrated_report = """
        综合财务数据、行业数据和市场数据分析：
        公司营收46.43亿元（同比-20.88%），低于行业平均增速-15%。
        毛利率30.74%，高于行业平均28%，体现成本优势。
        结合政策支持和市场需求，预计2025年业绩回升。
        """
        
        integrated_score = evaluator.evaluate_data_integration(integrated_report)
        
        # 数据孤立的报告
        isolated_report = """
        公司营收不错。行业发展良好。政策环境支持。
        """
        
        isolated_score = evaluator.evaluate_data_integration(isolated_report)
        
        assert integrated_score > isolated_score
        assert integrated_score >= 0.5
    
    def test_risk_coverage_evaluation(self, evaluator):
        """测试风险覆盖评估"""
        # 风险覆盖全面的报告
        risk_covered_report = """
        投资风险提示：
        1. 行业周期风险：农药价格波动影响盈利
        2. 环保政策风险：监管趋严可能导致停产
        3. 原材料价格风险：成本上涨压缩利润空间
        4. 市场竞争风险：新进入者加剧竞争
        5. 技术替代风险：新技术可能冲击传统产品
        """
        
        risk_score = evaluator.evaluate_risk_coverage(risk_covered_report)
        
        # 无风险提示的报告
        no_risk_report = """
        公司前景光明，投资价值显著，建议买入。
        """
        
        no_risk_score = evaluator.evaluate_risk_coverage(no_risk_report)
        
        assert risk_score > no_risk_score
        assert risk_score >= 0.7
        assert no_risk_score <= 0.2
    
    def test_quantum_enhanced_features_evaluation(self, evaluator):
        """测试量子增强特征评估"""
        # 包含量子特征的报告
        quantum_report = """
        基于量子并行分析，公司在多维度特征空间中表现突出：
        量子熵值0.85显示信息丰富度高，
        量子相干性0.72体现业务协同效应，
        特征重要性分析表明产业链优势权重最高。
        """
        
        quantum_score = evaluator.evaluate_quantum_enhanced_features(quantum_report)
        
        # 普通报告
        normal_report = """
        公司具备产业链优势，业务协同效应明显，
        信息披露充分，各项指标表现良好。
        """
        
        normal_score = evaluator.evaluate_quantum_enhanced_features(normal_report)
        
        assert quantum_score > normal_score
        assert quantum_score >= 0.6
    
    def test_similarity_calculation(self, evaluator, sample_generated_report, sample_template_report):
        """测试相似度计算"""
        similarity = evaluator._calculate_similarity(sample_generated_report, sample_template_report)
        
        assert isinstance(similarity, float)
        assert 0.0 <= similarity <= 1.0
        
        # 测试相同文本的相似度
        self_similarity = evaluator._calculate_similarity(sample_generated_report, sample_generated_report)
        assert self_similarity > 0.9  # 自身相似度应该很高
    
    def test_keyword_coverage_analysis(self, evaluator):
        """测试关键词覆盖分析"""
        text = """
        产业链优势明显，系统性分析显示公司竞争力强。
        多维度整合财务、市场、政策等因素。
        投资价值突出，风险可控。
        """
        
        keywords = ["产业链", "系统性", "多维度", "投资", "风险"]
        coverage = evaluator._calculate_keyword_coverage(text, keywords)
        
        assert isinstance(coverage, float)
        assert 0.0 <= coverage <= 1.0
        assert coverage == 1.0  # 所有关键词都被覆盖
    
    def test_batch_evaluation(self, evaluator, sample_template_report):
        """测试批量评估"""
        generated_reports = [
            "报告1：公司优势明显，投资价值突出",
            "报告2：基于系统性分析，多维度评估投资机会",
            "报告3：风险可控，建议关注"
        ]
        
        batch_scores = evaluator.batch_evaluate(generated_reports, sample_template_report)
        
        assert isinstance(batch_scores, list)
        assert len(batch_scores) == 3
        
        for scores in batch_scores:
            assert isinstance(scores, dict)
            assert 'overall_score' in scores
            assert 'dimension_scores' in scores
    
    def test_evaluation_consistency(self, evaluator, sample_generated_report, sample_template_report):
        """测试评估一致性"""
        # 多次评估同一报告，结果应该一致
        scores1 = evaluator.evaluate(sample_generated_report, sample_template_report)
        scores2 = evaluator.evaluate(sample_generated_report, sample_template_report)
        
        assert abs(scores1['overall_score'] - scores2['overall_score']) < 0.01
        
        for metric in scores1['dimension_scores']:
            assert abs(scores1['dimension_scores'][metric] - scores2['dimension_scores'][metric]) < 0.01


class TestMacroAnalysisEvaluatorIntegration:
    """中观分析评估器集成测试"""
    
    def test_full_evaluation_workflow(self):
        """测试完整评估流程"""
        # 加载测试数据
        loader = TestDataLoader()
        template_report = loader.get_template_report()
        
        # 创建评估器
        evaluator = MacroAnalysisEvaluator()
        
        # 模拟生成的报告（质量不同）
        high_quality_report = """
        安徽广信农化股份有限公司(603599)
        投资要点：
        
        系统性分析显示，公司在农药产业链中具备多重优势：
        
        1. 产业链优势：光气产能32万吨/年，构建成本护城河
        2. 技术优势：掌握核心合成工艺，产品纯度领先
        3. 市场优势：覆盖全球80+国家，品牌认知度高
        4. 政策优势：环保标准提升，淘汰落后产能
        
        多维度整合分析：
        - 财务维度：现金储备86.85亿元，负债率32.23%
        - 市场维度：农药需求刚性，转基因推广带来增量
        - 技术维度：新品投产，产品结构优化
        - 政策维度：行业准入门槛提升，龙头受益
        
        投资建议：目标价14.45元，上涨空间18%
        风险提示：关注原材料价格波动、环保政策变化
        """
        
        low_quality_report = """
        广信股份是个不错的公司，业绩还可以。
        农药行业发展前景良好，公司有一定优势。
        建议买入。
        """
        
        # 评估高质量报告
        high_scores = evaluator.evaluate(high_quality_report, template_report)
        
        # 评估低质量报告
        low_scores = evaluator.evaluate(low_quality_report, template_report)
        
        # 验证评估结果的合理性
        assert high_scores['overall_score'] > low_scores['overall_score']
        assert high_scores['overall_score'] >= 0.6  # 高质量报告应该得高分
        assert low_scores['overall_score'] <= 0.4   # 低质量报告应该得低分
        
        print("🎯 评估结果对比:")
        print(f"高质量报告总分: {high_scores['overall_score']:.3f}")
        print(f"低质量报告总分: {low_scores['overall_score']:.3f}")
        
        # 保存评估结果
        import json
        results = {
            "high_quality_evaluation": high_scores,
            "low_quality_evaluation": low_scores,
            "comparison": {
                "score_difference": high_scores['overall_score'] - low_scores['overall_score'],
                "quality_gap": "significant" if high_scores['overall_score'] - low_scores['overall_score'] > 0.3 else "moderate"
            }
        }
        
        output_path = "middle-report/data/test_outputs/evaluation_results.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"📊 评估结果已保存到: {output_path}")


def run_tests():
    """运行所有测试"""
    print("🚀 开始测试中观分析评估器...")
    
    # 运行基本测试
    pytest.main([__file__, "-v"])
    
    # 运行集成测试
    integration_test = TestMacroAnalysisEvaluatorIntegration()
    integration_test.test_full_evaluation_workflow()
    
    print("✅ 中观分析评估器测试完成!")


if __name__ == "__main__":
    run_tests()
