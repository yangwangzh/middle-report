"""
LLM客户端实现

支持多种大语言模型API的统一接口实现。
"""

import os
import asyncio
import aiohttp
import json
import logging
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseLLMClient(ABC):
    """LLM客户端基类"""
    
    @abstractmethod
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """生成文本的抽象方法"""
        pass
    
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """generate方法别名，兼容不同接口"""
        pass


class DeepSeekClient(BaseLLMClient):
    """DeepSeek API客户端"""
    
    def __init__(self, api_key: str = None, base_url: str = "https://api.deepseek.com/v1"):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        
        if not self.api_key:
            raise ValueError("DeepSeek API key is required. Set DEEPSEEK_API_KEY environment variable.")
    
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """使用DeepSeek API生成文本"""
        return await self._call_api(prompt, **kwargs)
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """generate方法别名"""
        return await self.generate_text(prompt, **kwargs)
    
    async def _call_api(self, prompt: str, **kwargs) -> str:
        """调用DeepSeek API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7),
            "stream": False
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result["choices"][0]["message"]["content"].strip()
                    else:
                        error_text = await response.text()
                        logger.error(f"DeepSeek API error {response.status}: {error_text}")
                        raise Exception(f"DeepSeek API error: {response.status}")
        except Exception as e:
            logger.error(f"DeepSeek API call failed: {e}")
            raise


class OpenAIClient(BaseLLMClient):
    """OpenAI API客户端"""
    
    def __init__(self, api_key: str = None, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url
        self.model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
    
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """使用OpenAI API生成文本"""
        return await self._call_api(prompt, **kwargs)
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """generate方法别名"""
        return await self.generate_text(prompt, **kwargs)
    
    async def _call_api(self, prompt: str, **kwargs) -> str:
        """调用OpenAI API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7)
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result["choices"][0]["message"]["content"].strip()
                    else:
                        error_text = await response.text()
                        logger.error(f"OpenAI API error {response.status}: {error_text}")
                        raise Exception(f"OpenAI API error: {response.status}")
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            raise


class QwenClient(BaseLLMClient):
    """通义千问 API客户端"""
    
    def __init__(self, api_key: str = None, base_url: str = "https://dashscope.aliyuncs.com/api/v1"):
        self.api_key = api_key or os.getenv("QWEN_API_KEY")
        self.base_url = base_url
        self.model = os.getenv("QWEN_MODEL", "qwen-turbo")
        
        if not self.api_key:
            raise ValueError("Qwen API key is required. Set QWEN_API_KEY environment variable.")
    
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """使用通义千问API生成文本"""
        return await self._call_api(prompt, **kwargs)
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """generate方法别名"""
        return await self.generate_text(prompt, **kwargs)
    
    async def _call_api(self, prompt: str, **kwargs) -> str:
        """调用通义千问API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "input": {
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            },
            "parameters": {
                "max_tokens": kwargs.get("max_tokens", 2000),
                "temperature": kwargs.get("temperature", 0.7)
            }
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/services/aigc/text-generation/generation",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result["output"]["choices"][0]["message"]["content"].strip()
                    else:
                        error_text = await response.text()
                        logger.error(f"Qwen API error {response.status}: {error_text}")
                        raise Exception(f"Qwen API error: {response.status}")
        except Exception as e:
            logger.error(f"Qwen API call failed: {e}")
            raise


class ClaudeClient(BaseLLMClient):
    """Claude API客户端"""
    
    def __init__(self, api_key: str = None, base_url: str = "https://api.anthropic.com/v1"):
        self.api_key = api_key or os.getenv("CLAUDE_API_KEY")
        self.base_url = base_url
        self.model = os.getenv("CLAUDE_MODEL", "claude-3-sonnet-20240229")
        
        if not self.api_key:
            raise ValueError("Claude API key is required. Set CLAUDE_API_KEY environment variable.")
    
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """使用Claude API生成文本"""
        return await self._call_api(prompt, **kwargs)
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """generate方法别名"""
        return await self.generate_text(prompt, **kwargs)
    
    async def _call_api(self, prompt: str, **kwargs) -> str:
        """调用Claude API"""
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7)
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/messages",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result["content"][0]["text"].strip()
                    else:
                        error_text = await response.text()
                        logger.error(f"Claude API error {response.status}: {error_text}")
                        raise Exception(f"Claude API error: {response.status}")
        except Exception as e:
            logger.error(f"Claude API call failed: {e}")
            raise


class LLMClientFactory:
    """LLM客户端工厂类"""
    
    @staticmethod
    def create_client(provider: str = None) -> BaseLLMClient:
        """
        创建LLM客户端
        
        Args:
            provider: 提供商名称 (deepseek, openai, qwen, claude)
                     如果为None，从环境变量LLM_PROVIDER读取
        
        Returns:
            LLM客户端实例
        """
        if provider is None:
            provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
        
        provider = provider.lower()
        
        if provider == "deepseek":
            return DeepSeekClient()
        elif provider == "openai":
            return OpenAIClient()
        elif provider == "qwen":
            return QwenClient()
        elif provider == "claude":
            return ClaudeClient()
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")


class MockLLMClient(BaseLLMClient):
    """模拟LLM客户端，用于测试"""
    
    def __init__(self):
        self.call_count = 0
        self.last_prompt = None
    
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """模拟生成文本"""
        self.call_count += 1
        self.last_prompt = prompt
        
        # 模拟生成的中观分析报告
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
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """generate方法别名"""
        return await self.generate_text(prompt, **kwargs)


# 便捷函数
def get_llm_client(provider: str = None) -> BaseLLMClient:
    """获取LLM客户端的便捷函数"""
    return LLMClientFactory.create_client(provider)


async def test_llm_client():
    """测试LLM客户端"""
    print("🧪 测试LLM客户端...")
    
    # 测试模拟客户端
    mock_client = MockLLMClient()
    response = await mock_client.generate_text("测试提示词")
    print(f"Mock客户端响应: {response[:100]}...")
    
    # 测试真实客户端（如果配置了环境变量）
    try:
        provider = os.getenv("LLM_PROVIDER", "mock")
        if provider != "mock":
            client = get_llm_client(provider)
            response = await client.generate_text("你好，请简单介绍一下你自己。")
            print(f"{provider.upper()}客户端响应: {response[:100]}...")
    except Exception as e:
        print(f"真实客户端测试失败: {e}")
    
    print("✅ LLM客户端测试完成!")


if __name__ == "__main__":
    asyncio.run(test_llm_client())
