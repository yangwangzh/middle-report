"""
中观分析报告生成器

基于提示词和输入数据生成中观分析报告。
"""

import asyncio
import logging
import numpy as np
import re
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


class MacroAnalysisGenerator:
    """
    中观分析报告生成器
    基于提示词和输入数据生成中观分析报告。
    """
    def __init__(self, llm_client: Any = None):
        """
        初始化中观分析报告生成器
        
        Args:
            llm_client: 大语言模型客户端，如果为None则需要后续设置
        """
        self.llm_client = llm_client
        logger.info("初始化中观分析报告生成器")

    def set_llm_client(self, llm_client: Any) -> None:
        """
        设置大语言模型客户端
        
        Args:
            llm_client: 大语言模型客户端
        """
        self.llm_client = llm_client
        logger.info("设置大语言模型客户端")

    async def generate(self, prompt: str, input_data: Dict[str, Any]) -> str:
        """
        生成中观分析报告
        
        Args:
            prompt: 提示词
            input_data: 输入数据，包含多个Agent的报告
        
        Returns:
            生成的中观分析报告
        """
        if self.llm_client is None:
            logger.error("未设置大语言模型客户端")
            return "错误：未设置大语言模型客户端"
        
        try:
            # 格式化提示词
            formatted_prompt = self._format_prompt(prompt, input_data)
            
            # 调用大语言模型 - 兼容性检查
            if hasattr(self.llm_client, "generate"):
                response = await self.llm_client.generate(formatted_prompt)
            elif hasattr(self.llm_client, "generate_text"):
                response = await self.llm_client.generate_text(formatted_prompt)
            else:
                raise AttributeError("LLM client must provide 'generate' or 'generate_text'")
            
            logger.info("生成中观分析报告成功")
            return response
        except Exception as e:
            logger.error(f"生成中观分析报告失败: {e}")
            return f"生成失败: {str(e)}"

    async def generate_with_rerank(
        self,
        prompt: str,
        input_data: Dict[str, Any],
        evaluator,
        template_report: str,
        num_candidates: int = 3
    ) -> str:
        """
        多候选生成 + 评估重排，返回评分最高的候选
        """
        if self.llm_client is None:
            raise RuntimeError("未设置大语言模型客户端")

        formatted_prompt = self._format_prompt(prompt, input_data)

        # 生成多个候选
        candidates = []
        for _ in range(num_candidates):
           if hasattr(self.llm_client, "generate"):
                text = await self.llm_client.generate(formatted_prompt)
           elif hasattr(self.llm_client, "generate_text"):
                text = await self.llm_client.generate_text(formatted_prompt)
           else:
                raise AttributeError("LLM client must provide 'generate' or 'generate_text'")
           candidates.append(text)

        # 评估并排序（取最高分）
        scores = [evaluator.evaluate(c, template_report).get("total_score", 0.0) for c in candidates]
        best_idx = int(np.argmax(scores))
        return candidates[best_idx]
    async def generate_batch(self, prompt: str, batch_data: List[Dict[str, Any]]) -> List[str]:
        """
        批量生成中观分析报告
        
        Args:
            prompt: 提示词
            batch_data: 批量输入数据
        
        Returns:
            批量生成的中观分析报告
        """
        tasks = [self.generate(prompt, data) for data in batch_data]
        results = await asyncio.gather(*tasks)
        return results

    def _format_prompt(self, prompt: str, data: Dict[str, Any]) -> str:
        """
        格式化提示词，填充输入数据
        
        Args:
            prompt: 提示词模板
            data: 输入数据
        
        Returns:
            格式化后的提示词
        """
        try:
            formatted_prompt = prompt
            
            # 直接进行顶层键替换（包括展开的agent报告数据）
            for key, value in data.items():
                if isinstance(value, str):
                    value_str = value.strip()
                elif isinstance(value, (dict, list)):
                    value_str = str(value)[:2000]  # 限制长度
                else:
                    value_str = str(value)
                
                placeholder = "{" + key + "}"
                formatted_prompt = formatted_prompt.replace(placeholder, value_str)
            
            # 如果未发生任何占位符替换，则自动追加输入数据摘要以完成“拼接”
            if formatted_prompt == prompt:
                try:
                    summary_parts = []
                    for k, v in data.items():
                        if isinstance(v, str) and v.strip():
                            summary_parts.append(f"{k}: {v[:500]}...")
                        elif isinstance(v, (dict, list)):
                            summary_parts.append(f"{k}: {str(v)[:300]}...")
                    if summary_parts:
                        formatted_prompt = (
                            f"{formatted_prompt}\n\n【输入数据摘要】\n" + "\n".join(summary_parts)
                        )
                        logger.info("ℹ️ 未检测到占位符替换，已自动追加输入数据摘要段落")
                except Exception as _:
                    # 若摘要构建异常，不影响主流程
                    pass
            
            # 添加调试日志
            logger.info(f"🔍 格式化提示词完成，数据键: {list(data.keys())}")
            logger.info(f"📏 提示词长度: {len(formatted_prompt)} 字符")
            
            # 检查是否还有未替换的占位符
            remaining_placeholders = re.findall(r'\{[^}]+\}', formatted_prompt)
            if remaining_placeholders:
                logger.warning(f"⚠️  仍有未替换的占位符: {remaining_placeholders}")
            else:
                logger.info("✅ 所有占位符已成功替换或已追加输入摘要")
            
            return formatted_prompt
        except Exception as e:
            logger.error(f"格式化提示词失败: {e}")
            return prompt
