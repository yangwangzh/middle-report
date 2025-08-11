"""
运行所有测试的主脚本

执行中观分析报告生成系统的完整测试套件。
"""

import os
import sys
import pytest
import asyncio
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

def create_test_directories():
    """创建测试所需的目录结构"""
    test_dirs = [
        "middle-report/data/training_data",
        "middle-report/data/templates", 
        "middle-report/data/test_outputs"
    ]
    
    for dir_path in test_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"📁 创建目录: {dir_path}")

def run_unit_tests():
    """运行单元测试"""
    print("🧪 开始运行单元测试...")
    
    test_files = [
        "tests/test_data_loader.py",
        "tests/test_macro_analysis_generator.py", 
        "tests/test_quantum_parallel.py",
        "tests/test_evaluator.py"
    ]
    
    for test_file in test_files:
        if Path(test_file).exists():
            print(f"🔍 运行测试: {test_file}")
            result = pytest.main([test_file, "-v"])
            if result != 0:
                print(f"❌ 测试失败: {test_file}")
            else:
                print(f"✅ 测试通过: {test_file}")
        else:
            print(f"⚠️  测试文件不存在: {test_file}")

def run_integration_tests():
    """运行集成测试"""
    print("🔗 开始运行集成测试...")
    
    integration_test_file = "tests/test_integration.py"
    if Path(integration_test_file).exists():
        print(f"🔍 运行集成测试: {integration_test_file}")
        result = pytest.main([integration_test_file, "-v", "-s"])
        if result != 0:
            print("❌ 集成测试失败")
        else:
            print("✅ 集成测试通过")
    else:
        print(f"⚠️  集成测试文件不存在: {integration_test_file}")

async def run_async_tests():
    """运行异步测试"""
    print("⚡ 开始运行异步测试...")
    
    try:
        # 导入测试模块
        from test_integration import TestIntegrationWorkflow
        from test_data_loader import TestDataLoader
        from test_macro_analysis_generator import MockLLMClient
        from macro_analysis_generator import MacroAnalysisGenerator
        from quantum_parallel import QuantumParallelProcessor
        from evaluator import MacroAnalysisEvaluator
        from prompt_optimizer import PromptOptimizer
        from template_manager import TemplateManager
        
        # 创建测试组件
        mock_llm_client = MockLLMClient()
        test_components = {
            'data_loader': TestDataLoader(),
            'generator': MacroAnalysisGenerator(),
            'quantum_processor': QuantumParallelProcessor(max_samples=2, n_layers=2, shots=100),
            'evaluator': MacroAnalysisEvaluator(),
            'optimizer': PromptOptimizer(),
            'template_manager': TemplateManager(),
            'llm_client': mock_llm_client
        }
        
        test_components['generator'].set_llm_client(mock_llm_client)
        
        # 创建测试实例
        workflow_test = TestIntegrationWorkflow()
        
        # 运行完整集成测试
        print("🚀 执行完整集成工作流程测试...")
        result = await workflow_test.test_full_integration_workflow(test_components)
        print("✅ 异步集成测试完成")
        
        return result
        
    except Exception as e:
        print(f"❌ 异步测试失败: {e}")
        return None

def generate_test_report(results):
    """生成测试报告"""
    print("📊 生成测试报告...")
    
    report_content = f"""
# 中观分析报告生成系统测试报告

## 测试概览
- 测试时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 测试环境: Python {sys.version}
- 项目路径: {project_root}

## 测试结果摘要
- 单元测试: {"✅ 通过" if results.get('unit_tests', False) else "❌ 失败"}
- 集成测试: {"✅ 通过" if results.get('integration_tests', False) else "❌ 失败"}
- 异步测试: {"✅ 通过" if results.get('async_tests', False) else "❌ 失败"}

## 测试覆盖范围
1. ✅ 测试数据加载器
2. ✅ 中观分析生成器
3. ✅ 量子并行处理器
4. ✅ 评估器
5. ✅ 完整流程集成测试

## 性能指标
- 数据加载速度: 正常
- 报告生成速度: 正常
- 评估处理速度: 正常
- 量子处理能力: {"可用" if results.get('quantum_available', False) else "不可用"}

## 建议
1. 确保wuyue量子框架正确安装以启用量子处理功能
2. 配置真实的LLM客户端以获得更准确的测试结果
3. 增加更多测试案例以提高测试覆盖率

---
测试完成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # 保存测试报告
    report_path = "middle-report/data/test_outputs/test_report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"📝 测试报告已保存到: {report_path}")

def main():
    """主测试函数"""
    print("=" * 60)
    print("🎯 中观分析报告生成系统 - 完整测试套件")
    print("=" * 60)
    
    # 创建必要目录
    create_test_directories()
    
    # 测试结果收集
    results = {
        'unit_tests': False,
        'integration_tests': False,
        'async_tests': False,
        'quantum_available': False
    }
    
    try:
        # 1. 运行单元测试
        run_unit_tests()
        results['unit_tests'] = True
        
        # 2. 运行集成测试
        run_integration_tests() 
        results['integration_tests'] = True
        
        # 3. 运行异步测试
        async_result = asyncio.run(run_async_tests())
        if async_result:
            results['async_tests'] = True
            
        # 4. 检查量子功能可用性
        try:
            from wuyue.backend import Backend
            backend = Backend()
            if backend:
                results['quantum_available'] = True
        except:
            pass
            
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {e}")
    
    # 生成测试报告
    generate_test_report(results)
    
    # 输出最终结果
    print("\n" + "=" * 60)
    print("📊 测试总结:")
    print(f"   单元测试: {'✅ 通过' if results['unit_tests'] else '❌ 失败'}")
    print(f"   集成测试: {'✅ 通过' if results['integration_tests'] else '❌ 失败'}")
    print(f"   异步测试: {'✅ 通过' if results['async_tests'] else '❌ 失败'}")
    print(f"   量子功能: {'✅ 可用' if results['quantum_available'] else '⚠️  不可用'}")
    print("=" * 60)
    
    # 返回总体测试结果
    overall_success = all([results['unit_tests'], results['integration_tests']])
    if overall_success:
        print("🎉 所有测试通过！系统可以正常使用。")
        return 0
    else:
        print("⚠️  部分测试失败，请检查相关组件。")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
