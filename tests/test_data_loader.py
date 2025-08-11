"""
测试数据加载器

用于加载和管理安徽广信农化股份有限公司的测试案例数据。
"""

import os
import json
from typing import Dict, List, Any
from pathlib import Path


class TestDataLoader:
    """测试数据加载器"""
    
    def __init__(self, test_data_dir: str = "D:/五岳编程框架/新建文件夹"):
        """
        初始化测试数据加载器
        
        Args:
            test_data_dir: 测试数据目录路径
        """
        self.test_data_dir = Path(test_data_dir)
        self.company_name = "安徽广信农化股份有限公司"
        self.test_data = {}
        
    def load_all_reports(self) -> Dict[str, Any]:
        """
        加载所有测试报告数据
        
        Returns:
            包含所有报告数据的字典
        """
        if not self.test_data_dir.exists():
            raise FileNotFoundError(f"测试数据目录不存在: {self.test_data_dir}")
            
        # 定义各种报告文件映射
        report_files = {
            "company_info": "安徽广信农化股份有限公司.txt",
            "financial_analysis": "财务分析报告.txt", 
            "industry_analysis": "行业分析报告.txt",
            "market_analysis": "市场分析报告.txt",
            "regional_analysis": "地区分析报告.txt",
            "policy_analysis": "农业政策报告.txt",
            "supply_chain_analysis": "上下游产业链分析报告.txt",
            "target_report": "安徽广信农化股份有限公司中观报告.txt"
        }
        
        # 加载各个报告
        for report_type, filename in report_files.items():
            file_path = self.test_data_dir / filename
            if file_path.exists():
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                    self.test_data[report_type] = content
                    print(f"✅ 成功加载: {filename}")
                except Exception as e:
                    print(f"❌ 加载失败: {filename}, 错误: {e}")
                    self.test_data[report_type] = ""
            else:
                print(f"⚠️  文件不存在: {filename}")
                self.test_data[report_type] = ""
                
        return self.test_data
    
    def get_agent_reports(self) -> Dict[str, str]:
        """
        获取各个Agent的报告数据，模拟多Agent系统的输出
        
        Returns:
            各Agent报告的字典
        """
        if not self.test_data:
            self.load_all_reports()
            
        return {
            "company_agent": self.test_data.get("company_info", ""),
            "financial_agent": self.test_data.get("financial_analysis", ""),
            "industry_agent": self.test_data.get("industry_analysis", ""),
            "market_agent": self.test_data.get("market_analysis", ""),
            "regional_agent": self.test_data.get("regional_analysis", ""),
            "policy_agent": self.test_data.get("policy_analysis", ""),
            "supply_chain_agent": self.test_data.get("supply_chain_analysis", "")
        }
    
    def get_template_report(self) -> str:
        """
        获取目标模板报告（中观报告）
        
        Returns:
            模板报告内容
        """
        if not self.test_data:
            self.load_all_reports()
            
        return self.test_data.get("target_report", "")
    
    def create_training_sample(self) -> Dict[str, Any]:
        """
        创建一个完整的训练样本
        
        Returns:
            包含输入数据和目标输出的训练样本
        """
        agent_reports = self.get_agent_reports()
        template_report = self.get_template_report()
        
        return {
            "input_data": {
                "company_name": self.company_name,
                "agent_reports": agent_reports,
                "analysis_focus": "中观层面分析",
                "report_type": "investment_highlights"
            },
            "target_output": template_report,
            "metadata": {
                "company_code": "603599",
                "industry": "农药化工",
                "region": "安徽省",
                "analysis_date": "2024-2025"
            }
        }
    
    def create_batch_training_data(self, batch_size: int = 8) -> List[Dict[str, Any]]:
        """
        创建批量训练数据（复制相同样本用于测试）
        
        Args:
            batch_size: 批次大小
            
        Returns:
            批量训练数据列表
        """
        base_sample = self.create_training_sample()
        batch_data = []
        
        for i in range(batch_size):
            # 为每个样本添加不同的变化，模拟真实场景
            sample = base_sample.copy()
            sample["metadata"]["sample_id"] = f"sample_{i+1}"
            sample["metadata"]["variation"] = f"variant_{i+1}"
            batch_data.append(sample)
            
        return batch_data
    
    def save_test_data_json(self, output_path: str = "middle-report/data/training_data/test_data.json"):
        """
        将测试数据保存为JSON格式
        
        Args:
            output_path: 输出文件路径
        """
        if not self.test_data:
            self.load_all_reports()
            
        # 创建输出目录
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 准备保存的数据
        save_data = {
            "company_name": self.company_name,
            "test_data": self.test_data,
            "training_sample": self.create_training_sample(),
            "batch_data": self.create_batch_training_data(8)
        }
        
        # 保存到JSON文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
            
        print(f"✅ 测试数据已保存到: {output_path}")


def main():
    """测试数据加载器的主函数"""
    loader = TestDataLoader()
    
    # 加载所有报告
    print("🚀 开始加载测试数据...")
    all_data = loader.load_all_reports()
    print(f"📊 共加载 {len(all_data)} 个报告文件")
    
    # 获取Agent报告
    agent_reports = loader.get_agent_reports()
    print(f"🤖 Agent报告数量: {len(agent_reports)}")
    
    # 获取模板报告
    template = loader.get_template_report()
    print(f"📋 模板报告长度: {len(template)} 字符")
    
    # 创建训练样本
    sample = loader.create_training_sample()
    print(f"📝 训练样本创建完成")
    
    # 保存测试数据
    loader.save_test_data_json()
    
    print("✅ 测试数据加载器测试完成!")


if __name__ == "__main__":
    main()
