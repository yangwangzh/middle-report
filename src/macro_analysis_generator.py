"""
中观分析报告生成器

基于提示词和输入数据生成中观分析报告。
"""

import asyncio
import logging
import numpy as np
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
            # 1) 若存在 agent_reports，拼装 agent_bundle 并支持子键替换
            agent_bundle = ""
            agent_reports = data.get("agent_reports") if isinstance(data, dict) else None
            if isinstance(agent_reports, dict):
                sections = []
                for k, v in agent_reports.items():
                    txt = str(v) if not isinstance(v, (dict, list)) else str(v)
                    txt = txt.strip()
                    sections.append(f"【{k}】\n{txt[:2000]}")  # 每段限长，避免提示词过长
                    # 支持 {agent_reports.key} 的占位符
                    formatted_prompt = formatted_prompt.replace("{agent_reports." + k + "}", txt[:2000])
                agent_bundle = "\n\n".join(sections)
                formatted_prompt = formatted_prompt.replace("{agent_bundle}", agent_bundle)

            # 2) 顶层键替换（保持原逻辑）
            for key, value in data.items():
                value_str = str(value) if not isinstance(value, (dict, list)) else str(value)[:2000]
                placeholder = "{" + key + "}"
                formatted_prompt = formatted_prompt.replace(placeholder, value_str)

            return formatted_prompt
        except Exception as e:
            logger.error(f"格式化提示词失败: {e}")
            return prompt
