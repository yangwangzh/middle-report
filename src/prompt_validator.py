"""
提示词变量完整性校验器

确保提示词优化过程中不丢失关键的上下文变量。
"""

import re
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)


class PromptValidator:
    """
    提示词变量完整性校验器
    确保提示词优化过程中保留所有必要的上下文变量
    """
    
    def __init__(self):
        """初始化校验器，定义必需的变量列表"""
        self.required_variables = [
            "{company_name}",
            "{company_agent}",
            "{financial_agent}",
            "{industry_agent}",
            "{market_agent}",
            "{policy_agent}",
            "{regional_agent}",
            "{supply_chain_agent}"
        ]
        
        self.optional_variables = [
            "{agent_bundle}",
            "{target_output}",
            "{template}"
        ]
        
        logger.info(f"🔍 初始化提示词校验器，必需变量: {len(self.required_variables)}个")
    
    def validate_prompt(self, prompt: str, guideline_mode: str = "templated") -> Dict[str, Any]:
        """
        校验提示词中的变量完整性
        
        Args:
            prompt: 待校验的提示词
            guideline_mode: 指南模式 ("variable_free" 或 "templated")
        
        Returns:
            校验结果字典
        """
        # DSPy variable_free模式下的特殊处理
        if guideline_mode == "variable_free":
            logger.info("📊 DSPy variable_free模式: 分析框架无需变量占位符（数据通过InputField传递）")
            return {
                "is_valid": True,
                "completion_rate": 1.0,
                "missing_required": [],
                "found_optional": [],
                "total_variables": 0,
                "unique_variables": 0,
                "mode": "variable_free",
                "note": "数据通过DSPy InputField单独传递，无需在框架中使用占位符"
            }
        
        # 传统模式下的变量检查
        # 提取提示词中的所有变量
        all_variables = re.findall(r'\{[^}]+\}', prompt)
        found_variables = set(all_variables)
        
        # 检查必需变量
        missing_required = []
        for var in self.required_variables:
            if var not in found_variables:
                missing_required.append(var)
        
        # 检查可选变量
        found_optional = []
        for var in self.optional_variables:
            if var in found_variables:
                found_optional.append(var)
        
        completion_rate = (len(self.required_variables) - len(missing_required)) / len(self.required_variables)
        
        result = {
            "is_valid": len(missing_required) == 0,
            "completion_rate": completion_rate,
            "missing_required": missing_required,
            "found_optional": found_optional,
            "total_variables": len(all_variables),
            "unique_variables": len(found_variables),
            "mode": "templated"
        }
        
        logger.info(f"📊 提示词校验结果: 完整率={completion_rate:.2f}, 缺失={len(missing_required)}个")
        
        return result
    
    def repair_prompt(self, prompt: str, original_prompt: str = None) -> str:
        """
        修复提示词，补充缺失的必需变量
        
        Args:
            prompt: 待修复的提示词
            original_prompt: 原始提示词（用于参考）
        
        Returns:
            修复后的提示词
        """
        validation_result = self.validate_prompt(prompt)
        
        if validation_result["is_valid"]:
            logger.info("✅ 提示词无需修复")
            return prompt
        
        logger.info(f"🔧 开始修复提示词，缺失变量: {validation_result['missing_required']}")
        
        # 修复策略1：从原始提示词中提取缺失变量的上下文
        repaired_prompt = prompt
        
        if original_prompt:
            # 尝试从原始提示词中找到缺失变量的上下文
            for missing_var in validation_result["missing_required"]:
                if missing_var in original_prompt:
                    # 提取包含该变量的行
                    lines = original_prompt.split('\n')
                    for line in lines:
                        if missing_var in line:
                            if line.strip() not in repaired_prompt:
                                repaired_prompt += f"\n{line.strip()}"
        
        # 修复策略2：添加标准的变量引用部分
        if validation_result["missing_required"]:
            missing_section = "\n\n【输入数据引用】\n"
            for var in validation_result["missing_required"]:
                if "company_name" in var:
                    missing_section += f"公司名称：{var}\n"
                elif "company_agent" in var:
                    missing_section += f"公司基本面：{var}\n"
                elif "financial_agent" in var:
                    missing_section += f"财务状况：{var}\n"
                elif "industry_agent" in var:
                    missing_section += f"行业环境：{var}\n"
                elif "market_agent" in var:
                    missing_section += f"市场地位：{var}\n"
                elif "policy_agent" in var:
                    missing_section += f"政策影响：{var}\n"
                elif "regional_agent" in var:
                    missing_section += f"区域因素：{var}\n"
                elif "supply_chain_agent" in var:
                    missing_section += f"产业链分析：{var}\n"
            
            repaired_prompt += missing_section
        
        # 验证修复结果
        repair_validation = self.validate_prompt(repaired_prompt)
        logger.info(f"🔧 修复完成，新完整率: {repair_validation['completion_rate']:.2f}")
        
        return repaired_prompt
    
    def get_variable_usage_stats(self, prompt: str) -> Dict[str, Any]:
        """
        获取变量使用统计信息
        
        Args:
            prompt: 提示词
        
        Returns:
            变量使用统计
        """
        all_variables = re.findall(r'\{[^}]+\}', prompt)
        variable_counts = {}
        
        for var in all_variables:
            variable_counts[var] = variable_counts.get(var, 0) + 1
        
        return {
            "variable_counts": variable_counts,
            "total_usage": len(all_variables),
            "unique_variables": len(variable_counts),
            "most_used": max(variable_counts.items(), key=lambda x: x[1]) if variable_counts else None
        }
    
    def compare_prompts(self, old_prompt: str, new_prompt: str) -> Dict[str, Any]:
        """
        比较两个提示词的变量差异
        
        Args:
            old_prompt: 旧提示词
            new_prompt: 新提示词
        
        Returns:
            比较结果
        """
        old_vars = set(re.findall(r'\{[^}]+\}', old_prompt))
        new_vars = set(re.findall(r'\{[^}]+\}', new_prompt))
        
        added_vars = new_vars - old_vars
        removed_vars = old_vars - new_vars
        common_vars = old_vars & new_vars
        
        return {
            "added_variables": list(added_vars),
            "removed_variables": list(removed_vars),
            "common_variables": list(common_vars),
            "variable_stability": len(common_vars) / max(len(old_vars), 1),
            "change_summary": f"添加{len(added_vars)}个, 删除{len(removed_vars)}个, 保留{len(common_vars)}个"
        }


def test_prompt_validator():
    """测试提示词校验器"""
    validator = PromptValidator()
    
    # 测试完整的提示词
    complete_prompt = """
    作为专业分析师，基于以下信息：
    公司：{company_name}
    基本面：{agent_reports.company_agent}
    财务：{agent_reports.financial_agent}
    行业：{agent_reports.industry_agent}
    市场：{agent_reports.market_agent}
    政策：{agent_reports.policy_agent}
    区域：{agent_reports.regional_agent}
    产业链：{agent_reports.supply_chain_agent}
    """
    
    # 测试不完整的提示词
    incomplete_prompt = """
    请分析公司{company_name}的投资价值，
    基于财务数据{agent_reports.financial_agent}
    """
    
    print("🧪 测试完整提示词:")
    result1 = validator.validate_prompt(complete_prompt)
    print(f"   完整率: {result1['completion_rate']:.2f}")
    print(f"   是否有效: {result1['is_valid']}")
    
    print("\n🧪 测试不完整提示词:")
    result2 = validator.validate_prompt(incomplete_prompt)
    print(f"   完整率: {result2['completion_rate']:.2f}")
    print(f"   缺失变量: {result2['missing_required']}")
    
    print("\n🔧 修复不完整提示词:")
    repaired = validator.repair_prompt(incomplete_prompt, complete_prompt)
    result3 = validator.validate_prompt(repaired)
    print(f"   修复后完整率: {result3['completion_rate']:.2f}")
    
    print("✅ 提示词校验器测试完成!")


if __name__ == "__main__":
    test_prompt_validator()
