"""
LLM客户端实现

支持多种大语言模型API的统一接口实现。
"""

import os
import asyncio
import aiohttp
import json
import logging
import time
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

# 配置详细日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('llm_client.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # 设置为DEBUG级别获取更多信息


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


# 调试辅助：始终输出完整提示词到日志
def _log_prompt_preview(provider: str, prompt: str, *, phase: str = "提示词预览", truncate_len: int = 300) -> None:
    try:
        logger.debug(f"📝 {phase}(完整)：\n" + "="*80 + f"\n{prompt}\n" + "="*80)
    except Exception as e:
        logger.debug(f"⚠️ 记录提示词预览失败: {e}")


def _strip_code_fences(text: str) -> str:
    """移除以Markdown代码围栏包裹的内容，提取内部文本。"""
    try:
        import re as _re
        # 完整包裹形式：```json ... ``` 或 ``` ... ```
        m = _re.match(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", text, _re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # 文本中任意位置的围栏块
        m2 = _re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, _re.IGNORECASE)
        if m2:
            return m2.group(1).strip()
        return text
    except Exception:
        return text


class DeepSeekClient(BaseLLMClient):
    """DeepSeek API客户端"""
    
    def __init__(self, api_key: str = None, base_url: str = "https://api.deepseek.com/v1"):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        
        logger.info(f"🔧 初始化DeepSeek客户端")
        logger.info(f"   - API端点: {self.base_url}")
        logger.info(f"   - 模型: {self.model}")
        logger.info(f"   - API Key: {'已配置' if self.api_key else '未配置'}")
        
        if not self.api_key:
            logger.error("❌ DeepSeek API Key未配置")
            raise ValueError("DeepSeek API key is required. Set DEEPSEEK_API_KEY environment variable.")
    
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """使用DeepSeek API生成文本"""
        return await self._call_api(prompt, **kwargs)
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """generate方法别名"""
        return await self.generate_text(prompt, **kwargs)
    
    async def _call_api(self, prompt: str, **kwargs) -> str:
        """调用DeepSeek API"""
        start_time = time.time()
        request_url = f"{self.base_url}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": kwargs.get("max_tokens", 5000),
            "temperature": kwargs.get("temperature", 0.1),
            "stream": False
        }
        
        # 结构化请求日志（默认截断显示；可通过环境变量改为完整输出或落盘）
        logger.info("🚀 发起DeepSeek API请求")
        logger.info(f"   - URL: {request_url}")
        logger.info(f"   - 模型: {self.model}")
        logger.info(f"   - 提示词长度: {len(prompt)} 字符")
        logger.info(f"   - max_tokens: {payload['max_tokens']}")
        logger.info(f"   - temperature: {payload['temperature']}")
        _log_prompt_preview("deepseek", prompt, phase="提示词预览", truncate_len=300)
        
        try:
            connector = aiohttp.TCPConnector(limit=100, limit_per_host=30, ttl_dns_cache=300, use_dns_cache=True)
            timeout = aiohttp.ClientTimeout(total=300, connect=60, sock_read=240)
            async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                logger.debug("🔗 开始建立连接...")
                async with session.post(request_url, headers=headers, json=payload) as response:
                    elapsed_time = time.time() - start_time
                    logger.info(f"📡 收到响应 - 状态码: {response.status}, 耗时: {elapsed_time:.2f}秒")
                    if response.status == 200:
                        result = await response.json()
                        content = result["choices"][0]["message"]["content"].strip()
                        logger.info("✅ API调用成功")
                        logger.info(f"   - 响应长度: {len(content)} 字符")
                        logger.info(f"   - 总耗时: {elapsed_time:.2f}秒")
                        # 完整响应内容（不截断）
                        logger.debug("📄 完整响应内容(原始):\n" + "="*80 + f"\n{content}\n" + "="*80)
                         # 在返回前移除可能的Markdown代码围栏
                        cleaned = _strip_code_fences(content)
                        logger.debug("📄 完整响应内容(去围栏):\n" + "="*80 + f"\n{cleaned}\n" + "="*80)
                        return cleaned
                    else:
                        error_text = await response.text()
                        logger.error(f"❌ DeepSeek API错误 - 状态码: {response.status}")
                        logger.error(f"   - 错误内容: {error_text[:500]}{'...' if len(error_text)>500 else ''}")
                        logger.error(f"   - 请求耗时: {elapsed_time:.2f}秒")
                        raise Exception(f"DeepSeek API error: {response.status} - {error_text}")
        except asyncio.TimeoutError as e:
            elapsed_time = time.time() - start_time
            logger.error("⏱️ DeepSeek API请求超时")
            logger.error(f"   - 超时时间: {elapsed_time:.2f}秒")
            logger.error(f"   - 错误详情: {e}")
            raise Exception(f"DeepSeek API timeout after {elapsed_time:.2f}s")
        except aiohttp.ClientConnectorError as e:
            elapsed_time = time.time() - start_time
            logger.error("🔌 DeepSeek API连接错误")
            logger.error(f"   - 连接失败时间: {elapsed_time:.2f}秒")
            logger.error(f"   - 错误类型: {type(e).__name__}")
            logger.error(f"   - 错误详情: {e}")
            logger.error("   - 可能原因: 网络连接问题、代理设置、DNS解析失败")
            raise Exception(f"DeepSeek API connection failed: {e}")
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error("💥 DeepSeek API调用异常")
            logger.error(f"   - 异常时间: {elapsed_time:.2f}秒")
            logger.error(f"   - 异常类型: {type(e).__name__}")
            logger.error(f"   - 异常详情: {e}")
            raise Exception(f"DeepSeek API call failed: {e}")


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
        start_time = time.time()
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
            "temperature": kwargs.get("temperature", 0.1)
        }
        request_url = f"{self.base_url}/chat/completions"
        # 结构化请求日志（默认截断显示；可通过环境变量改为完整输出或落盘）
        logger.info("🚀 发起OpenAI API请求")
        logger.info(f"   - URL: {request_url}")
        logger.info(f"   - 模型: {self.model}")
        logger.info(f"   - 提示词长度: {len(prompt)} 字符")
        logger.info(f"   - max_tokens: {payload['max_tokens']}")
        logger.info(f"   - temperature: {payload['temperature']}")
        _log_prompt_preview("openai", prompt, phase="提示词预览", truncate_len=300)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(request_url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as response:
                    elapsed = time.time() - start_time
                    logger.info(f"📡 收到响应 - 状态码: {response.status}, 耗时: {elapsed:.2f}秒")
                    if response.status == 200:
                        result = await response.json()
                        content = result["choices"][0]["message"]["content"].strip()
                        logger.info("✅ API调用成功 | 响应长度: %d 字符", len(content))
                        logger.debug("📄 响应预览(截断500):\n" + "="*80 + f"\n{(content[:500]+'...') if len(content)>500 else content}\n" + "="*80)
                        return content
                    else:
                        error_text = await response.text()
                        logger.error(f"❌ OpenAI API错误 {response.status}: {error_text[:500]}{'...' if len(error_text)>500 else ''}")
                        raise Exception(f"OpenAI API error: {response.status}")
        except Exception as e:
            logger.error(f"💥 OpenAI API调用异常: {e}")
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
        start_time = time.time()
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
                "temperature": kwargs.get("temperature", 0.1)
            }
        }
        request_url = f"{self.base_url}/services/aigc/text-generation/generation"
        # 结构化请求日志（默认截断显示；可通过环境变量改为完整输出或落盘）
        logger.info("🚀 发起Qwen API请求")
        logger.info(f"   - URL: {request_url}")
        logger.info(f"   - 模型: {self.model}")
        logger.info(f"   - 提示词长度: {len(prompt)} 字符")
        logger.info(f"   - max_tokens: {payload['parameters']['max_tokens']}")
        logger.info(f"   - temperature: {payload['parameters']['temperature']}")
        _log_prompt_preview("qwen", prompt, phase="提示词预览", truncate_len=300)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(request_url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as response:
                    elapsed = time.time() - start_time
                    logger.info(f"📡 收到响应 - 状态码: {response.status}, 耗时: {elapsed:.2f}秒")
                    if response.status == 200:
                        result = await response.json()
                        content = result["output"]["choices"][0]["message"]["content"].strip()
                        logger.info("✅ API调用成功 | 响应长度: %d 字符", len(content))
                        logger.debug("📄 响应预览(截断500):\n" + "="*80 + f"\n{(content[:500]+'...') if len(content)>500 else content}\n" + "="*80)
                        return content
                    else:
                        error_text = await response.text()
                        logger.error(f"❌ Qwen API错误 {response.status}: {error_text[:500]}{'...' if len(error_text)>500 else ''}")
                        raise Exception(f"Qwen API error: {response.status}")
        except Exception as e:
            logger.error(f"💥 Qwen API调用异常: {e}")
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
        start_time = time.time()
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
            "temperature": kwargs.get("temperature", 0.1)
        }
        request_url = f"{self.base_url}/messages"
        # 结构化请求日志（默认截断显示；可通过环境变量改为完整输出或落盘）
        logger.info("🚀 发起Claude API请求")
        logger.info(f"   - URL: {request_url}")
        logger.info(f"   - 模型: {self.model}")
        logger.info(f"   - 提示词长度: {len(prompt)} 字符")
        logger.info(f"   - max_tokens: {payload['max_tokens']}")
        logger.info(f"   - temperature: {payload['temperature']}")
        _log_prompt_preview("claude", prompt, phase="提示词预览", truncate_len=300)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(request_url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as response:
                    elapsed = time.time() - start_time
                    logger.info(f"📡 收到响应 - 状态码: {response.status}, 耗时: {elapsed:.2f}秒")
                    if response.status == 200:
                        result = await response.json()
                        content = result["content"][0]["text"].strip()
                        logger.info("✅ API调用成功 | 响应长度: %d 字符", len(content))
                        logger.debug("📄 响应预览(截断500):\n" + "="*80 + f"\n{(content[:500]+'...') if len(content)>500 else content}\n" + "="*80)
                        return content
                    else:
                        error_text = await response.text()
                        logger.error(f"❌ Claude API错误 {response.status}: {error_text[:500]}{'...' if len(error_text)>500 else ''}")
                        raise Exception(f"Claude API error: {response.status}")
        except Exception as e:
            logger.error(f"💥 Claude API调用异常: {e}")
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
    if provider is None:
        provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
    
    logger.info(f"🎯 创建LLM客户端")
    logger.info(f"   - 提供商: {provider}")
    logger.info(f"   - 环境变量LLM_PROVIDER: {os.getenv('LLM_PROVIDER', '未设置')}")
    
    # 检查相关环境变量
    env_vars = {
        "deepseek": ["DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"],
        "openai": ["OPENAI_API_KEY", "OPENAI_BASE_URL"],
        "qwen": ["QWEN_API_KEY", "QWEN_BASE_URL"],
        "claude": ["CLAUDE_API_KEY", "CLAUDE_BASE_URL"]
    }
    
    if provider in env_vars:
        logger.info(f"   - 检查{provider.upper()}环境变量:")
        for var in env_vars[provider]:
            value = os.getenv(var)
            if value:
                if "API_KEY" in var:
                    logger.info(f"     ✅ {var}: {'*' * 8}...{value[-4:] if len(value) > 4 else '****'}")
                else:
                    logger.info(f"     ✅ {var}: {value}")
            else:
                logger.warning(f"     ⚠️  {var}: 未设置")
    
    try:
        client = LLMClientFactory.create_client(provider)
        logger.info(f"✅ {provider.upper()}客户端创建成功")
        return client
    except Exception as e:
        logger.error(f"❌ {provider.upper()}客户端创建失败: {e}")
        raise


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
