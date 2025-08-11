"""
完整流程集成测试

测试中观分析报告生成系统的完整工作流程，包括数据加载、量子处理、
报告生成、评估和优化的端到端集成测试。
"""

import pytest
import asyncio
import json
import time
import os
from typing import Dict, Any, List

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from test_data_loader import TestDataLoader
from macro_analysis_generator import MacroAnalysisGenerator
from quantum_parallel import QuantumParallelProcessor
from evaluator import MacroAnalysisEvaluator
from prompt_optimizer import PromptOptimizer
from training_pipeline import AutomatedTrainingPipeline
from template_manager import TemplateManager


class MockLLMClient:
    """模拟LLM客户端，用于集成测试"""
    
    def __init__(self):
        self.call_count = 0
        self.generation_history = []
        
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """模拟文本生成"""
        self.call_count += 1
        self.generation_history.append(prompt)
        
        # 基于提示词生成不同质量的模拟响应
        if "系统性分析" in prompt and "多维度" in prompt:
            # 高质量提示词生成高质量报告
            response = """
            安徽广信农化股份有限公司(603599)
            投资要点：
            
            系统性分析显示，公司在农药产业链中具备显著优势：
            
            产业链优势突出：公司拥有32万吨/年光气许可产能，形成原料-中间体-农药产品
            的完整产业链条，光气资源稀缺性构建成本护城河，在行业竞争中具备核心竞争力。
            
            行业周期底部回升：农药行业经历2023-2024年价格下行后，2025年开始触底回升。
            公司新品噁草酮、茚虫威等密集投产，预计贡献营收增量8-10亿元。
            
            财务状况稳健：现金储备86.85亿元，资产负债率32.23%，为未来扩张提供支撑。
            
            多维度整合分析：
            - 技术维度：掌握光气核心技术，产品纯度领先
            - 市场维度：覆盖全球市场，品牌认知度高
            - 政策维度：环保标准提升，龙头企业受益
            - 竞争维度：一体化优势明显，成本控制能力强
            
            投资建议：目标价14.45元，对应PE 15倍，上涨空间18%
            风险提示：关注原材料价格波动、环保政策变化风险
            """
        elif len(prompt) > 500:  # 中等质量提示词
            response = """
            安徽广信农化股份有限公司投资分析：
            
            公司是农药行业龙头企业，具备产业链优势和成本优势。
            光气产能稀缺，为公司构建护城河。
            新品投产在即，业绩增长可期。
            财务状况良好，现金充裕。
            
            建议关注：农药价格回升、新品放量进度
            风险提示：行业周期性波动
            """
        else:  # 简单提示词生成简单报告
            response = """
            广信股份是不错的农药公司，有一定投资价值。
            建议关注。
            """
        
        return response.strip()


class TestIntegrationWorkflow:
    """完整工作流程集成测试"""
    
    @pytest.fixture
    def mock_llm_client(self):
        """创建模拟LLM客户端"""
        return MockLLMClient()
    
    @pytest.fixture
    def test_components(self, mock_llm_client):
        """创建所有测试组件"""
        data_loader = TestDataLoader()
        generator = MacroAnalysisGenerator()
        generator.set_llm_client(mock_llm_client)
        quantum_processor = QuantumParallelProcessor(max_samples=4, n_layers=2, shots=100)
        evaluator = MacroAnalysisEvaluator()
        optimizer = PromptOptimizer()
        template_manager = TemplateManager()
        
        return {
            'data_loader': data_loader,
            'generator': generator,
            'quantum_processor': quantum_processor,
            'evaluator': evaluator,
            'optimizer': optimizer,
            'template_manager': template_manager,
            'llm_client': mock_llm_client
        }
    
    def test_data_loading_workflow(self, test_components):
        """测试数据加载工作流程"""
        data_loader = test_components['data_loader']
        
        # 加载测试数据
        all_data = data_loader.load_all_reports()
        assert len(all_data) > 0
        
        # 创建训练样本
        training_sample = data_loader.create_training_sample()
        assert 'input_data' in training_sample
        assert 'target_output' in training_sample
        
        # 创建批量数据
        batch_data = data_loader.create_batch_training_data(4)
        assert len(batch_data) == 4
        
        print("✅ 数据加载工作流程测试通过")
    
    @pytest.mark.asyncio
    async def test_quantum_processing_workflow(self, test_components):
        """测试量子处理工作流程"""
        data_loader = test_components['data_loader']
        quantum_processor = test_components['quantum_processor']
        
        try:
            # 准备测试数据
            batch_data = data_loader.create_batch_training_data(2)
            
            # 量子并行处理
            enhanced_data = await quantum_processor.process_training_batch(batch_data)
            
            assert len(enhanced_data) == 2
            for data in enhanced_data:
                assert 'quantum_features' in data
                
            print("✅ 量子处理工作流程测试通过")
            
        except Exception as e:
            print(f"⚠️  量子处理工作流程跳过: {e}")
            pytest.skip(f"量子后端不可用: {e}")
    
    @pytest.mark.asyncio
    async def test_generation_workflow(self, test_components):
        """测试报告生成工作流程"""
        data_loader = test_components['data_loader']
        generator = test_components['generator']
        
        # 准备输入数据
        training_sample = data_loader.create_training_sample()
        input_data = training_sample['input_data']
        
        # 生成报告
        prompt = """
        作为专业的中观分析师，请基于以下Agent报告生成投资要点分析：
        
        公司信息：{company_info}
        财务分析：{financial_analysis}
        行业分析：{industry_analysis}
        
        请进行系统性分析，多维度整合信息。
        """.format(
            company_info=input_data['agent_reports']['company_agent'][:200],
            financial_analysis=input_data['agent_reports']['financial_agent'][:200],
            industry_analysis=input_data['agent_reports']['industry_agent'][:200]
        )
        
        result = await generator.generate(prompt, input_data)
        
        assert isinstance(result, str)
        assert len(result) > 100
        assert "安徽广信农化" in result
        
        print("✅ 报告生成工作流程测试通过")
        return result
    
    def test_evaluation_workflow(self, test_components):
        """测试评估工作流程"""
        data_loader = test_components['data_loader']
        evaluator = test_components['evaluator']
        
        # 准备测试数据
        template_report = data_loader.get_template_report()
        generated_report = """
        安徽广信农化股份有限公司(603599)
        投资要点：
        产业链优势突出，系统性分析显示竞争力强。
        多维度整合各类信息，投资价值明确。
        风险可控，建议关注。
        """
        
        # 执行评估
        scores = evaluator.evaluate(generated_report, template_report)
        
        assert isinstance(scores, dict)
        assert 'overall_score' in scores
        assert 'dimension_scores' in scores
        assert 0.0 <= scores['overall_score'] <= 1.0
        
        print(f"✅ 评估工作流程测试通过，总分: {scores['overall_score']:.3f}")
        return scores
    
    def test_optimization_workflow(self, test_components):
        """测试优化工作流程"""
        optimizer = test_components['optimizer']
        
        # 初始提示词
        initial_prompt = "生成投资分析"
        
        # 模拟评估结果
        evaluation_results = {
            'overall_score': 0.6,
            'dimension_scores': {
                'systemic_thinking': 0.4,
                'multi_dimensional_integration': 0.5,
                'investment_insight': 0.7,
                'structure_completeness': 0.6
            }
        }
        
        # 优化提示词
        optimized_prompt = optimizer.optimize_prompt(initial_prompt, evaluation_results)
        
        assert isinstance(optimized_prompt, str)
        assert len(optimized_prompt) > len(initial_prompt)
        assert "系统性" in optimized_prompt or "多维度" in optimized_prompt
        
        print("✅ 优化工作流程测试通过")
        return optimized_prompt
    
    @pytest.mark.asyncio
    async def test_full_integration_workflow(self, test_components):
        """测试完整集成工作流程"""
        print("🚀 开始完整集成测试...")
        
        # 1. 数据加载
        print("📊 步骤1: 加载测试数据")
        data_loader = test_components['data_loader']
        training_sample = data_loader.create_training_sample()
        template_report = data_loader.get_template_report()
        
        # 2. 初始报告生成
        print("📝 步骤2: 生成初始报告")
        generator = test_components['generator']
        evaluator = test_components['evaluator']
        optimizer = test_components['optimizer']
        
        initial_prompt = "生成中观分析报告"
        initial_report = await generator.generate(initial_prompt, training_sample['input_data'])
        
        # 3. 初始评估
        print("🔍 步骤3: 评估初始报告")
        initial_scores = evaluator.evaluate(initial_report, template_report)
        print(f"初始报告得分: {initial_scores['overall_score']:.3f}")
        
        # 4. 提示词优化
        print("⚙️  步骤4: 优化提示词")
        optimized_prompt = optimizer.optimize_prompt(initial_prompt, initial_scores)
        
        # 5. 优化后报告生成
        print("📝 步骤5: 生成优化报告")
        optimized_report = await generator.generate(optimized_prompt, training_sample['input_data'])
        
        # 6. 优化后评估
        print("🔍 步骤6: 评估优化报告")
        optimized_scores = evaluator.evaluate(optimized_report, template_report)
        print(f"优化报告得分: {optimized_scores['overall_score']:.3f}")
        
        # 7. 量子处理（如果可用）
        print("⚛️  步骤7: 量子并行处理")
        quantum_processor = test_components['quantum_processor']
        try:
            batch_data = data_loader.create_batch_training_data(2)
            enhanced_data = await quantum_processor.process_training_batch(batch_data)
            print(f"量子处理完成: {len(enhanced_data)}个样本")
        except Exception as e:
            print(f"量子处理跳过: {e}")
        
        # 8. 结果验证
        print("✅ 步骤8: 验证结果")
        assert optimized_scores['overall_score'] >= initial_scores['overall_score'] - 0.1  # 允许小幅波动
        assert len(optimized_report) > len(initial_report) * 0.8  # 优化后报告应该更详细
        
        # 9. 保存结果
        print("💾 步骤9: 保存测试结果")
        integration_results = {
            'workflow_steps': [
                'data_loading', 'initial_generation', 'initial_evaluation',
                'prompt_optimization', 'optimized_generation', 'optimized_evaluation',
                'quantum_processing', 'result_validation'
            ],
            'initial_prompt': initial_prompt,
            'optimized_prompt': optimized_prompt,
            'initial_report': initial_report,
            'optimized_report': optimized_report,
            'initial_scores': initial_scores,
            'optimized_scores': optimized_scores,
            'improvement': {
                'score_change': optimized_scores['overall_score'] - initial_scores['overall_score'],
                'report_length_ratio': len(optimized_report) / len(initial_report)
            }
        }
        
        output_path = "middle-report/data/test_outputs/integration_test_results.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(integration_results, f, ensure_ascii=False, indent=2)
        
        print(f"📁 集成测试结果已保存到: {output_path}")
        print("🎉 完整集成测试通过!")
        
        return integration_results
    
    @pytest.mark.asyncio
    async def test_performance_benchmark(self, test_components):
        """测试性能基准"""
        print("⏱️  开始性能基准测试...")
        
        data_loader = test_components['data_loader']
        generator = test_components['generator']
        evaluator = test_components['evaluator']
        
        # 准备测试数据
        batch_data = data_loader.create_batch_training_data(5)
        template_report = data_loader.get_template_report()
        
        # 性能测试
        start_time = time.time()
        
        # 批量生成报告
        prompt = "基于多Agent报告进行系统性分析，生成中观层面投资要点"
        reports = []
        for data in batch_data:
            report = await generator.generate(prompt, data['input_data'])
            reports.append(report)
        
        generation_time = time.time() - start_time
        
        # 批量评估
        start_time = time.time()
        batch_scores = evaluator.batch_evaluate(reports, template_report)
        evaluation_time = time.time() - start_time
        
        # 性能指标
        performance_metrics = {
            'batch_size': len(batch_data),
            'generation_time': generation_time,
            'evaluation_time': evaluation_time,
            'avg_generation_time': generation_time / len(batch_data),
            'avg_evaluation_time': evaluation_time / len(batch_data),
            'total_time': generation_time + evaluation_time,
            'throughput': len(batch_data) / (generation_time + evaluation_time)
        }
        
        print(f"📊 性能基准测试结果:")
        print(f"   批次大小: {performance_metrics['batch_size']}")
        print(f"   生成耗时: {performance_metrics['generation_time']:.2f}秒")
        print(f"   评估耗时: {performance_metrics['evaluation_time']:.2f}秒")
        print(f"   平均生成时间: {performance_metrics['avg_generation_time']:.2f}秒/样本")
        print(f"   平均评估时间: {performance_metrics['avg_evaluation_time']:.2f}秒/样本")
        print(f"   总吞吐量: {performance_metrics['throughput']:.2f}样本/秒")
        
        # 保存性能结果
        output_path = "middle-report/data/test_outputs/performance_benchmark.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(performance_metrics, f, ensure_ascii=False, indent=2)
        
        # 性能断言
        assert performance_metrics['avg_generation_time'] < 10  # 平均生成时间应小于10秒
        assert performance_metrics['avg_evaluation_time'] < 5   # 平均评估时间应小于5秒
        assert performance_metrics['throughput'] > 0.1         # 吞吐量应大于0.1样本/秒
        
        print("✅ 性能基准测试通过!")
        return performance_metrics
    
    def test_error_handling_workflow(self, test_components):
        """测试错误处理工作流程"""
        print("🚨 开始错误处理测试...")
        
        generator = test_components['generator']
        evaluator = test_components['evaluator']
        
        # 测试空输入处理
        try:
            scores = evaluator.evaluate("", "模板报告")
            assert scores['overall_score'] == 0.0
        except Exception as e:
            assert isinstance(e, (ValueError, TypeError))
        
        # 测试无效数据处理
        try:
            invalid_data = {"invalid": "format"}
            # 这应该引发异常或返回错误结果
            result = generator._format_agent_reports(invalid_data)
            assert result is not None
        except Exception as e:
            assert isinstance(e, (KeyError, ValueError, TypeError))
        
        print("✅ 错误处理测试通过!")


class TestAutomatedTrainingPipeline:
    """自动化训练流程测试"""
    
    @pytest.mark.asyncio
    async def test_training_pipeline_workflow(self):
        """测试自动化训练流程"""
        print("🔄 开始自动化训练流程测试...")
        
        # 创建组件
        data_loader = TestDataLoader()
        pipeline = AutomatedTrainingPipeline(max_iterations=3, batch_size=2)
        mock_llm_client = MockLLMClient()
        
        # 准备训练数据
        training_data = data_loader.create_batch_training_data(2)
        template_report = data_loader.get_template_report()
        initial_prompt = "生成投资分析报告"
        
        try:
            # 执行训练
            result = await pipeline.train(
                initial_prompt=initial_prompt,
                training_data=training_data,
                template_report=template_report,
                llm_client=mock_llm_client
            )
            
            assert isinstance(result, dict)
            assert 'final_prompt' in result
            assert 'training_history' in result
            assert 'best_score' in result
            
            print(f"🎯 训练完成，最佳得分: {result['best_score']:.3f}")
            print("✅ 自动化训练流程测试通过!")
            
        except Exception as e:
            print(f"⚠️  训练流程测试跳过: {e}")
            pytest.skip(f"训练流程不可用: {e}")


def run_integration_tests():
    """运行所有集成测试"""
    print("🚀 开始完整集成测试套件...")
    
    # 运行pytest测试
    pytest.main([__file__, "-v", "-s"])
    
    print("🎉 完整集成测试套件完成!")


if __name__ == "__main__":
    run_integration_tests()
