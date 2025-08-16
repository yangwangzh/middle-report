# test_dspy_jsonadapter.py
"""
DSPy JSONAdapter 测试文件
用于单独测试DSPy的JSON解析功能，不影响现有代码
"""

import os
import sys
import asyncio
import logging
from typing import Dict, Any

# 添加源码路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# 设置环境变量
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 导入必要的模块
try:
    import dspy
    from dspy import Example
    DSPY_AVAILABLE = True
    print("✅ DSPy 导入成功")
except ImportError as e:
    print(f"❌ DSPy 导入失败: {e}")
    DSPY_AVAILABLE = False
    sys.exit(1)

# 导入LLM客户端
try:
    from llm_clients import get_llm_client, MockLLMClient
    print("✅ LLM客户端导入成功")
except ImportError as e:
    print(f"❌ LLM客户端导入失败: {e}")
    sys.exit(1)

# 加载环境变量
from dotenv import load_dotenv
load_dotenv()

# 配置DSPy使用DeepSeek API
dspy.configure(
    lm=dspy.LM(
        model='openai/deepseek-chat',  # 使用openai前缀
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        api_base="https://api.deepseek.com/v1",  # DeepSeek的API端点
        max_tokens=5000,
        temperature=0.1
    )
)
print("✅ 使用DSPy标准接口配置DeepSeek")

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleTestSignature(dspy.Signature):
    """简单的测试签名 - 只有两个字段"""
    input_text = dspy.InputField(desc="输入文本")
    
    # 按照期望顺序定义输出字段
    reasoning = dspy.OutputField(desc="推理过程")
    result = dspy.OutputField(desc="结果")


class SimpleTestModule(dspy.Module):
    """简单的测试模块"""
    
    def __init__(self):
        super().__init__()
        self.processor = dspy.ChainOfThought(SimpleTestSignature)
    
    def forward(self, input_text):
        return self.processor(input_text=input_text)


class MacroTestSignature(dspy.Signature):
    """中观分析测试签名"""
    input_data = dspy.InputField(desc="输入数据")
    
    # 按照你的代码中期望的字段顺序
    reasoning = dspy.OutputField(desc="分析推理过程")
    macro_analysis = dspy.OutputField(desc="中观分析报告")


class MacroTestModule(dspy.Module):
    """中观分析测试模块"""
    
    def __init__(self):
        super().__init__()
        self.analyzer = dspy.ChainOfThought(MacroTestSignature)
    
    def forward(self, input_data):
        return self.analyzer(input_data=input_data)


class EvaluationTestSignature(dspy.Signature):
    """评估测试签名"""
    generated_report = dspy.InputField(desc="生成的报告")
    template_report = dspy.InputField(desc="模板报告")
    
    # 按照你的评估器期望的字段顺序
    reasoning = dspy.OutputField(desc="评估推理过程")
    quality_scores = dspy.OutputField(desc="质量评分")
    improvement_suggestions = dspy.OutputField(desc="改进建议")
    overall_assessment = dspy.OutputField(desc="总体评估")


class EvaluationTestModule(dspy.Module):
    """评估测试模块"""
    
    def __init__(self):
        super().__init__()
        self.evaluator = dspy.ChainOfThought(EvaluationTestSignature)
    
    def forward(self, generated_report, template_report):
        return self.evaluator(
            generated_report=generated_report,
            template_report=template_report
        )


class DebugDSPyLM(dspy.LM):
    """调试版DSPy语言模型适配器"""
    
    def __init__(self, llm_client):
        self.llm_client = llm_client
        super().__init__("debug-test-llm")
    
    async def generate(self, prompt=None, messages=None, **kwargs):
        if prompt is None and messages:
            prompt = self._messages_to_prompt(messages)
        if prompt is None:
            prompt = ""
        
        print(f"\n📝 DSPy发送的原始参数:")
        print(f"   prompt: {prompt[:200]}..." if len(str(prompt)) > 200 else f"   prompt: {prompt}")
        print(f"   messages: {messages}")
        print(f"   kwargs: {kwargs}")
        
        # 获取响应
        if hasattr(self.llm_client, "generate"):
            response = await self.llm_client.generate(prompt, **kwargs)
        elif hasattr(self.llm_client, "generate_text"):
            response = await self.llm_client.generate_text(prompt, **kwargs)
        else:
            response = ""
        
        print(f"\n📄 返回给DSPy的响应:")
        print(f"   类型: {type(response)}")
        print(f"   长度: {len(response) if response else 0}")
        print(f"   内容: {repr(response)}")
        
        # 验证JSON格式
        try:
            import json
            parsed = json.loads(response)
            print(f"   JSON验证: ✅ 有效, 字段: {list(parsed.keys())}")
        except Exception as e:
            print(f"   JSON验证: ❌ 无效, 错误: {e}")
        
        return response
    
    def __call__(self, prompt=None, messages=None, *args, **kwargs):
        """同步调用接口 - 简化版本"""
        print(f"\n🔄 DSPy同步调用:")
        print(f"   prompt参数: {bool(prompt)}")
        print(f"   messages参数: {bool(messages)}")
        
        # 直接使用asyncio运行
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已有事件循环，使用线程
                import threading
                result_holder = {'result': None, 'error': None}
                
                def _worker():
                    try:
                        new_loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(new_loop)
                        result = new_loop.run_until_complete(
                            self.generate(prompt=prompt, messages=messages, **kwargs)
                        )
                        result_holder['result'] = result
                    except Exception as e:
                        result_holder['error'] = e
                    finally:
                        new_loop.close()
                
                thread = threading.Thread(target=_worker)
                thread.start()
                thread.join()
                
                if result_holder['error']:
                    raise result_holder['error']
                return result_holder['result']
            else:
                return loop.run_until_complete(
                    self.generate(prompt=prompt, messages=messages, **kwargs)
                )
        except RuntimeError:
            # 没有事件循环，创建新的
            return asyncio.run(self.generate(prompt=prompt, messages=messages, **kwargs))
    
    def _messages_to_prompt(self, messages):
        """将messages转换为prompt"""
        if not messages:
            return ""
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"[{role}] {content}")
        result = "\n".join(parts)
        print(f"   messages转换结果: {result[:100]}...")
        return result


async def test_simple_json():
    """测试1: 最简单的JSON输出"""
    print("\n🧪 测试1: 最简单的JSON输出")
    print("-" * 50)
    
    try:
        # 原代码
        # llm_client = get_llm_client()
        # custom_lm = DebugDSPyLM(llm_client)
        # dspy.configure(lm=custom_lm)

        # 新代码 - 直接使用DSPy标准接口
        import os
        dspy.configure(
            lm=dspy.LM(
                model='openai/deepseek-chat',
                api_key=os.getenv("DEEPSEEK_API_KEY"),
                api_base="https://api.deepseek.com/v1",
                max_tokens=5000,
                temperature=0.1
            )
        )
        print("✅ 使用DSPy标准接口配置DeepSeek")

        # 创建模块
        module = SimpleTestModule()
        
        # 测试输入
        test_input = """
        请输出一个简单的JSON对象，包含reasoning和result两个字段。
        
        严格按照以下格式输出（不要添加任何其他文本）:
        {"reasoning": "这是推理过程", "result": "这是结果"}
        """
        
        # 执行测试
        print("执行DSPy调用...")
        prediction = module(input_text=test_input)
        
        print(f"\n✅ DSPy预测结果:")
        print(f"   reasoning: {getattr(prediction, 'reasoning', '未找到')}")
        print(f"   result: {getattr(prediction, 'result', '未找到')}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试1失败: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_macro_analysis():
    """测试2: 中观分析JSON输出"""
    print("\n🧪 测试2: 中观分析JSON输出")
    print("-" * 50)
    
    try:
        # 创建模块
        module = MacroTestModule()
        
        # 测试输入
        test_input = """
        请分析安徽广信农化公司。
        
        严格按照以下JSON格式输出（不要添加任何其他文本）:
        {"reasoning": "分析推理过程", "macro_analysis": "中观分析报告内容"}
        """
        
        # 执行测试
        print("执行DSPy调用...")
        prediction = module(input_data=test_input)
        
        print(f"\n✅ DSPy预测结果:")
        print(f"   reasoning: {getattr(prediction, 'reasoning', '未找到')}")
        print(f"   macro_analysis: {getattr(prediction, 'macro_analysis', '未找到')}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试2失败: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_evaluation():
    """测试3: 评估JSON输出"""
    print("\n🧪 测试3: 评估JSON输出")
    print("-" * 50)
    
    try:
        # 创建模块
        module = EvaluationTestModule()
        
        # 测试输入
        generated_report = "这是生成的报告"
        template_report = "这是模板报告"
        
        # 执行测试
        print("执行DSPy调用...")
        prediction = module(
            generated_report=generated_report,
            template_report=template_report
        )
        
        print(f"\n✅ DSPy预测结果:")
        print(f"   reasoning: {getattr(prediction, 'reasoning', '未找到')}")
        print(f"   quality_scores: {getattr(prediction, 'quality_scores', '未找到')}")
        print(f"   improvement_suggestions: {getattr(prediction, 'improvement_suggestions', '未找到')}")
        print(f"   overall_assessment: {getattr(prediction, 'overall_assessment', '未找到')}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试3失败: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_manual_json_parsing():
    """测试4: 手动测试JSON解析"""
    print("\n🧪 测试4: 手动测试JSON解析")
    print("-" * 50)
    
    # 模拟LLM返回的各种JSON格式
    test_cases = [
        # 正常格式
        '{"reasoning": "test reasoning", "result": "test result"}',
        
        # 带换行的格式
        '''{\n  "reasoning": "test reasoning",\n  "result": "test result"\n}''',
        
        # 带代码块的格式
        '''```json\n{"reasoning": "test reasoning", "result": "test result"}\n```''',
        
        # 你的实际输出格式
        '{"reasoning": "生成报告在系统性思维方面表现突出", "macro_analysis": "安徽广信农化股份有限公司作为国内农药行业龙头..."}',
    ]
    
    for i, test_json in enumerate(test_cases):
        print(f"\n测试用例 {i+1}:")
        print(f"输入: {test_json}")
        
        try:
            # 尝试直接解析
            import json
            parsed = json.loads(test_json.strip())
            print(f"✅ 直接JSON解析成功: {list(parsed.keys())}")
        except json.JSONDecodeError as e:
            print(f"❌ 直接JSON解析失败: {e}")
            
            # 尝试清理后解析
            try:
                # 移除代码块
                cleaned = test_json.strip()
                if cleaned.startswith('```json'):
                    cleaned = cleaned[7:]
                if cleaned.endswith('```'):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()
                
                parsed = json.loads(cleaned)
                print(f"✅ 清理后JSON解析成功: {list(parsed.keys())}")
            except json.JSONDecodeError as e2:
                print(f"❌ 清理后JSON解析仍失败: {e2}")
    
    return True  # 手动JSON解析测试完成


async def main():
    """主测试函数"""
    print("🚀 开始DSPy JSONAdapter测试")
    print("="*80)
    
    if not DSPY_AVAILABLE:
        print("❌ DSPy不可用，退出测试")
        return
    
    # 运行测试
    tests = [test_manual_json_parsing]
    
    results = []
    for test_func in tests:
        try:
            result = await test_func()
            results.append(result)
        except Exception as e:
            print(f"❌ 测试 {test_func.__name__} 出现异常: {e}")
            results.append(False)
    
    # 汇总结果
    print("\n" + "="*80)
    print("📊 测试结果汇总:")
    for i, (test_func, result) in enumerate(zip(tests, results)):
        status = "✅ 通过" if result else "❌ 失败"
        print(f"   {i+1}. {test_func.__name__}: {status}")


if __name__ == "__main__":
    asyncio.run(main())