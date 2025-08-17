"""
框架增强模块

负责根据DSPy评估建议和MIPROv2优化指令来增强分析框架
"""

import logging
import json
import os
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class FrameworkEnhancer:
    """
    分析框架增强器
    
    使用DSPy评估建议和MIPROv2优化指令来智能增强投资分析框架
    """
    
    def __init__(self):
        self.enhancement_history = []
    
    async def enhance_framework(
        self, 
        current_framework: str, 
        dspy_suggestions: str, 
        mipro_json_path: str, 
        llm_client,
        iteration: int = 0
    ) -> tuple[str, bool]:
        """
        增强分析框架
        
        Args:
            current_framework: 当前的分析框架
            dspy_suggestions: DSPy评估建议（来自最终评估）
            mipro_json_path: MIPROv2优化程序的JSON文件路径
            llm_client: LLM客户端
            iteration: 当前迭代轮次
            
        Returns:
            tuple: (增强后的分析框架, 是否成功增强)
        """
        try:
            logger.info(f"🔧 开始框架增强（第{iteration+1}轮）...")
            
            # 1. 处理DSPy建议
            dspy_text = self._format_dspy_suggestions(dspy_suggestions)
            
            # 2. 读取MIPROv2优化指令
            mipro_text = self._extract_mipro_instructions(mipro_json_path)
            
            # 3. 构造增强提示词
            enhancement_prompt = self._build_enhancement_prompt(
                current_framework, dspy_text, mipro_text, iteration
            )
            
            # 4. 调用LLM进行框架增强
            enhanced_framework = await self._call_llm_for_enhancement(
                enhancement_prompt, llm_client
            )
            
            # 5. 验证和记录
            if self._validate_enhanced_framework(enhanced_framework, current_framework):
                self._record_enhancement_history(
                    iteration, current_framework, enhanced_framework, 
                    dspy_text, mipro_text
                )
                logger.info(f"✅ 框架增强成功：{len(current_framework)} → {len(enhanced_framework)} 字符")
                return enhanced_framework, True
            else:
                logger.warning("⚠️ 框架增强结果异常，保持原框架")
                return current_framework, False
                
        except Exception as e:
            logger.error(f"❌ 框架增强失败：{e}")
            return current_framework, False
    
    def _format_dspy_suggestions(self, dspy_suggestions: str) -> str:
        """格式化DSPy建议"""
        if not dspy_suggestions or not isinstance(dspy_suggestions, str):
            return "无"
        
        # 直接使用原始建议文本
        return dspy_suggestions.strip()
    
    def _extract_mipro_instructions(self, mipro_json_path: str) -> str:
        """从MIPROv2 JSON文件中提取优化指令"""
        try:
            if not os.path.exists(mipro_json_path):
                logger.warning(f"⚠️ MIPROv2文件不存在：{mipro_json_path}")
                return "无"
            
            with open(mipro_json_path, 'r', encoding='utf-8') as f:
                program_data = json.load(f)
            
            # 提取指令
            if 'analyzer.predict' in program_data:
                signature = program_data['analyzer.predict'].get('signature', {})
                instructions = signature.get('instructions', '')
                
                if instructions:
                    logger.info(f"✅ 成功提取MIPROv2优化指令 ({len(instructions)} 字符)")
                    return instructions
                else:
                    logger.warning("⚠️ MIPROv2文件中未找到指令内容")
                    return "无"
            else:
                logger.warning("⚠️ MIPROv2文件格式不正确")
                return "无"
                
        except Exception as e:
            logger.error(f"❌ 提取MIPROv2指令失败：{e}")
            return "无"
    
    def _build_enhancement_prompt(
        self, 
        current_framework: str, 
        dspy_text: str, 
        mipro_text: str, 
        iteration: int
    ) -> str:
        """构建框架增强提示词"""
        return f"""你是一个专业的投资分析框架优化专家。请根据以下信息优化投资分析框架。

【当前分析框架】
{current_framework}

【DSPy评估建议】（来自最终质量评估）
{dspy_text}

【MIPROv2优化指令】（来自自动优化程序）
{mipro_text}

【优化要求】
1. 这是第{iteration+1}轮框架优化，请在保持核心结构的基础上进行精准改进
2. 重点关注DSPy评估建议中指出的质量问题
3. 参考MIPROv2优化指令中的结构化改进方向
4. 保持七维分析结构和权重分配不变
5. 确保输出结构要求（【结论】【论证】【风险与对策】【可操作建议】）不变
6. 保持专业性、可操作性和逻辑连贯性
7. 只对需要改进的部分进行优化，避免大幅改动整体架构

【输出要求】
请输出优化后的完整分析框架，保持原有的格式和结构："""
    
    async def _call_llm_for_enhancement(self, prompt: str, llm_client) -> str:
        """调用LLM进行框架增强"""
        try:
            # 直接使用generate方法，这是所有LLM客户端的标准接口
            enhanced_framework = await llm_client.generate(
                prompt,
                max_tokens=2000,
                temperature=0.2
            )
            
            return enhanced_framework.strip() if enhanced_framework else ""
            
        except Exception as e:
            logger.error(f"❌ LLM框架增强调用失败：{e}")
            return ""
    
    def _validate_enhanced_framework(self, enhanced_framework: str, original_framework: str) -> bool:
        """验证增强后的框架是否合理"""
        if not enhanced_framework:
            return False
        
        # 基本长度检查
        if len(enhanced_framework) < 200:
            logger.warning(f"⚠️ 增强框架过短：{len(enhanced_framework)} 字符")
            return False
        
        # 长度变化检查（不应该变化过大）
        length_ratio = len(enhanced_framework) / len(original_framework)
        if length_ratio < 0.5 or length_ratio > 3.0:
            logger.warning(f"⚠️ 增强框架长度变化过大：{length_ratio:.2f}x")
            return False
        
        # 基本结构检查 - 放宽要求，只要包含大部分关键词即可
        required_keywords = ['分析', '投资', '风险', '建议']
        found_keywords = [kw for kw in required_keywords if kw in enhanced_framework]
        missing_keywords = [kw for kw in required_keywords if kw not in enhanced_framework]
        
        # 只要找到至少2个关键词就认为有效
        if len(found_keywords) >= 2:
            logger.info(f"✅ 增强框架验证通过，包含关键词：{found_keywords}")
            return True
        else:
            logger.warning(f"⚠️ 增强框架缺少关键词：{missing_keywords}，仅包含：{found_keywords}")
            return False
    
    def _record_enhancement_history(
        self, 
        iteration: int, 
        original_framework: str, 
        enhanced_framework: str,
        dspy_suggestions: str, 
        mipro_instructions: str
    ):
        """记录增强历史"""
        history_entry = {
            'iteration': iteration + 1,
            'original_length': len(original_framework),
            'enhanced_length': len(enhanced_framework),
            'length_change': len(enhanced_framework) - len(original_framework),
            'dspy_suggestions_length': len(dspy_suggestions),
            'mipro_instructions_length': len(mipro_instructions),
            'enhancement_ratio': len(enhanced_framework) / len(original_framework)
        }
        
        self.enhancement_history.append(history_entry)
        logger.debug(f"📝 已记录第{iteration+1}轮增强历史")
    
    def get_enhancement_summary(self) -> Dict[str, Any]:
        """获取增强历史摘要"""
        if not self.enhancement_history:
            return {}
        
        total_enhancements = len(self.enhancement_history)
        avg_length_change = sum(h['length_change'] for h in self.enhancement_history) / total_enhancements
        avg_enhancement_ratio = sum(h['enhancement_ratio'] for h in self.enhancement_history) / total_enhancements
        
        return {
            'total_enhancements': total_enhancements,
            'average_length_change': avg_length_change,
            'average_enhancement_ratio': avg_enhancement_ratio,
            'enhancement_history': self.enhancement_history
        }
