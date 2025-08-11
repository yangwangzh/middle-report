"""
中观分析生成器测试

测试中观分析报告生成器的功能。
"""

import pytest
import asyncio
import json
from typing import Dict, Any
from unittest.mock import Mock, AsyncMock

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from macro_analysis_generator import MacroAnalysisGenerator
from test_data_loader import TestDataLoader


class MockLLMClient:
    """模拟LLM客户端"""
    
    def __init__(self):
        self.call_count = 0
        self.last_prompt = None
        
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """模拟文本生成"""
        self.call_count += 1
        self.last_prompt = prompt
        
        # 模拟生成的中观分析报告
        mock_response = """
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
        
        return mock_response.strip()


class TestMacroAnalysisGenerator:
    """中观分析生成器测试类"""
    
    @pytest.fixture
    def mock_llm_client(self):
        """创建模拟LLM客户端"""
        return MockLLMClient()
    
    @pytest.fixture
    def generator(self, mock_llm_client):
        """创建中观分析生成器实例"""
        generator = MacroAnalysisGenerator()
        generator.set_llm_client(mock_llm_client)
        return generator
    
    @pytest.fixture
    def test_data_loader(self):
        """创建测试数据加载器"""
        return TestDataLoader()
    
    @pytest.fixture
    def sample_input_data(self, test_data_loader):
        """创建样本输入数据"""
        return test_data_loader.create_training_sample()["input_data"]
    
    def test_generator_initialization(self):
        """测试生成器初始化"""
        generator = MacroAnalysisGenerator()
        assert generator.llm_client is None
        
        mock_client = MockLLMClient()
        generator.set_llm_client(mock_client)
        assert generator.llm_client == mock_client
    
    @pytest.mark.asyncio
    async def test_generate_basic(self, generator, sample_input_data):
        """测试基本报告生成"""
        prompt = """
        基于以下Agent报告，生成中观分析：
        
        公司信息：{company_info}
        财务分析：{financial_analysis}
        行业分析：{industry_analysis}
        市场分析：{market_analysis}
        
        请生成投资要点分析。
        """.format(
            company_info=sample_input_data["agent_reports"]["company_agent"][:200] + "...",
            financial_analysis=sample_input_data["agent_reports"]["financial_agent"][:200] + "...",
            industry_analysis=sample_input_data["agent_reports"]["industry_agent"][:200] + "...",
            market_analysis=sample_input_data["agent_reports"]["market_agent"][:200] + "..."
        )
        
        result = await generator.generate(prompt, sample_input_data)
        
        # 验证结果
        assert isinstance(result, str)
        assert len(result) > 0
        assert "安徽广信农化" in result
        assert "投资要点" in result
        
        # 验证LLM客户端被调用
        assert generator.llm_client.call_count == 1
        assert generator.llm_client.last_prompt == prompt
    
    @pytest.mark.asyncio
    async def test_generate_with_different_prompts(self, generator, sample_input_data):
        """测试不同提示词的生成效果"""
        prompts = [
            "生成简要的投资要点分析",
            "生成详细的中观层面分析报告",
            "基于多Agent报告整合生成投资建议"
        ]
        
        results = []
        for prompt in prompts:
            result = await generator.generate(prompt, sample_input_data)
            results.append(result)
            
        # 验证所有结果都有效
        assert len(results) == 3
        for result in results:
            assert isinstance(result, str)
            assert len(result) > 0
            
        # 验证LLM客户端被多次调用
        assert generator.llm_client.call_count == 3
    
    def test_format_agent_reports(self, generator, sample_input_data):
        """测试Agent报告格式化"""
        formatted = generator._format_agent_reports(sample_input_data["agent_reports"])
        
        assert isinstance(formatted, str)
        assert "公司Agent报告" in formatted
        assert "财务Agent报告" in formatted
        assert "行业Agent报告" in formatted
        assert len(formatted) > 0
    
    def test_extract_key_insights(self, generator, sample_input_data):
        """测试关键洞察提取"""
        agent_reports = sample_input_data["agent_reports"]
        insights = generator._extract_key_insights(agent_reports)
        
        assert isinstance(insights, dict)
        assert "financial_highlights" in insights
        assert "industry_trends" in insights
        assert "market_opportunities" in insights
        assert "risk_factors" in insights
    
    @pytest.mark.asyncio
    async def test_generate_with_template(self, generator, sample_input_data):
        """测试使用模板生成报告"""
        template = """
        {company_name}投资要点：
        
        1. 产业链优势：{supply_chain_advantage}
        2. 行业趋势：{industry_trend}
        3. 财务状况：{financial_status}
        4. 投资建议：{investment_advice}
        """
        
        result = await generator.generate_with_template(template, sample_input_data)
        
        assert isinstance(result, str)
        assert sample_input_data["company_name"] in result
        assert "投资要点" in result
    
    @pytest.mark.asyncio
    async def test_batch_generate(self, generator, test_data_loader):
        """测试批量生成"""
        batch_data = test_data_loader.create_batch_training_data(3)
        
        prompt = "生成中观分析报告"
        results = await generator.batch_generate(prompt, batch_data)
        
        assert len(results) == 3
        for result in results:
            assert isinstance(result, str)
            assert len(result) > 0
            
        # 验证批量调用
        assert generator.llm_client.call_count == 3
    
    def test_validate_output_format(self, generator):
        """测试输出格式验证"""
        # 测试有效格式
        valid_output = """
        安徽广信农化股份有限公司(603599)
        投资要点：
        1. 产业链优势明显
        2. 财务状况良好
        3. 市场前景广阔
        """
        assert generator._validate_output_format(valid_output) == True
        
        # 测试无效格式
        invalid_output = "简单的文本，没有结构"
        assert generator._validate_output_format(invalid_output) == False
    
    @pytest.mark.asyncio
    async def test_error_handling(self, generator, sample_input_data):
        """测试错误处理"""
        # 模拟LLM客户端错误
        async def mock_error_generate(prompt: str, **kwargs):
            raise Exception("模拟LLM错误")
            
        generator.llm_client.generate_text = mock_error_generate
        
        with pytest.raises(Exception):
            await generator.generate("测试提示词", sample_input_data)
    
    def test_prompt_optimization_suggestions(self, generator, sample_input_data):
        """测试提示词优化建议"""
        current_prompt = "生成投资分析"
        suggestions = generator._get_prompt_optimization_suggestions(current_prompt, sample_input_data)
        
        assert isinstance(suggestions, list)
        assert len(suggestions) > 0
        for suggestion in suggestions:
            assert isinstance(suggestion, str)
            assert len(suggestion) > 0


class TestMacroAnalysisGeneratorIntegration:
    """中观分析生成器集成测试"""
    
    @pytest.mark.asyncio
    async def test_full_workflow(self):
        """测试完整工作流程"""
        # 加载测试数据
        loader = TestDataLoader()
        training_sample = loader.create_training_sample()
        
        # 创建生成器
        generator = MacroAnalysisGenerator()
        mock_client = MockLLMClient()
        generator.set_llm_client(mock_client)
        
        # 生成报告
        prompt = """
        作为专业的中观分析师，请基于以下多Agent报告生成投资要点分析：
        
        公司基本信息：{company_info}
        财务分析：{financial_analysis}
        行业分析：{industry_analysis}
        市场分析：{market_analysis}
        政策分析：{policy_analysis}
        供应链分析：{supply_chain_analysis}
        
        请生成结构化的投资要点，包含：
        1. 核心竞争优势
        2. 行业地位与趋势
        3. 财务状况评估
        4. 投资建议与风险提示
        """
        
        result = await generator.generate(prompt, training_sample["input_data"])
        
        # 验证结果质量
        assert isinstance(result, str)
        assert len(result) > 500  # 确保生成了足够详细的内容
        assert "安徽广信农化" in result
        assert "投资要点" in result or "投资建议" in result
        
        print("🎯 生成的中观分析报告:")
        print("=" * 50)
        print(result)
        print("=" * 50)
        
        # 保存测试结果
        output_path = "middle-report/data/test_outputs/generated_macro_analysis.txt"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"📝 测试结果已保存到: {output_path}")


def run_tests():
    """运行所有测试"""
    print("🚀 开始测试中观分析生成器...")
    
    # 运行基本测试
    pytest.main([__file__, "-v"])
    
    # 运行集成测试
    integration_test = TestMacroAnalysisGeneratorIntegration()
    asyncio.run(integration_test.test_full_workflow())
    
    print("✅ 中观分析生成器测试完成!")


if __name__ == "__main__":
    run_tests()
