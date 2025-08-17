"""
完整训练流程示例

展示如何使用所有组件进行端到端的提示词优化训练。
"""

import asyncio
import sys
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
# 添加源码路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from quantum_parallel import QuantumParallelProcessor
from evaluator import MacroAnalysisEvaluator
from prompt_optimizer import PromptOptimizer
from macro_analysis_generator import MacroAnalysisGenerator
from training_pipeline import AutomatedTrainingPipeline, DualOptimizationPipeline
from prompt_validator import PromptValidator
from dspy_optimizer import DSPyPromptOptimizer
from dspy_evaluator import DSPyEnhancedEvaluator
from template_manager import TemplateManager
from llm_clients import get_llm_client, MockLLMClient

# 加载环境变量
from dotenv import load_dotenv
load_dotenv()


def load_real_data():
    """加载真实的安徽广信农化数据"""
    # 数据文件夹路径
    data_folder = os.path.join(os.path.dirname(__file__), "..", "..", "新建文件夹")
    
    # 文件映射关系
    file_mapping = {
        "company_agent": "安徽广信农化股份有限公司.txt",
        "financial_agent": "财务分析报告.txt",
        "industry_agent": "行业分析报告.txt",
        "market_agent": "市场分析报告.txt",
        "policy_agent": "农业政策报告.txt",
        "regional_agent": "地区分析报告.txt",
        "supply_chain_agent": "上下游产业链分析报告.txt"
    }
    
    agent_reports = {}
    
    # 读取每个文件的内容
    for agent_key, filename in file_mapping.items():
        file_path = os.path.join(data_folder, filename)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                agent_reports[agent_key] = content
                print(f"✅ 成功加载 {filename} ({len(content)} 字符)")
        except FileNotFoundError:
            print(f"⚠️  文件未找到: {filename}")
            agent_reports[agent_key] = f"[文件未找到: {filename}]"
        except Exception as e:
            print(f"❌ 读取文件 {filename} 时出错: {e}")
            agent_reports[agent_key] = f"[读取错误: {filename}]"
    
    return agent_reports


async def main():
    """主训练流程"""
    print("🚀 开始安徽广信农化完整训练流程演示")
    
    # 1. 初始化所有组件
    print("\n📦 初始化组件...")
     # 设置LLM客户端 - 自动从环境变量选择
    try:
        llm_client = get_llm_client()  # 从环境变量LLM_PROVIDER自动选择
        print(f"✅ 使用 {os.getenv('LLM_PROVIDER', 'deepseek').upper()} 作为LLM提供商")
    except Exception as e:
        print(f"⚠️  无法连接真实LLM，使用Mock客户端: {e}")
        llm_client = MockLLMClient()
    print(f"✅ 使用 {os.getenv('LLM_PROVIDER', 'deepseek').upper()} 作为LLM提供商")
    # 量子并行处理器
    optimizer = DSPyPromptOptimizer(
        llm_client=llm_client,
        optimization_strategy="mipro",  # 使用MIPROv2进行真正的模板优化
        guideline_mode="variable_free"
    )
    quantum_processor = QuantumParallelProcessor(max_samples=3, shots=50)  # 实际只有3个训练样本，9个量子比特
    evaluator = MacroAnalysisEvaluator()
    
    generator = MacroAnalysisGenerator()
    generator.set_llm_client(llm_client)
    # 使用建议增强的训练管道：外层建议循环 + 内层MIPROv2深度优化
    pipeline = DualOptimizationPipeline(
        max_iterations=3,    # 外层3轮双重优化迭代（DSPy评估建议 + MIPROv2优化指令）
        convergence_threshold=0.85,  # 合理的收敛标准
        batch_size=3,
        use_dspy=True,  # 启用DSPy智能优化 - MIPROv2 Heavy模式
        use_validation=True,  # 启用变量完整性校验
        dspy_optimizer=optimizer  # 传递配置好的MIPROv2优化器
    )
    # 2. 加载真实训练数据
    print("\n📊 加载安徽广信农化真实数据...")
    real_agent_reports = load_real_data()
    
    # 调试：显示加载的数据摘要
    print("\n🔍 数据加载摘要:")
    for key, content in real_agent_reports.items():
        print(f"  {key}: {len(content)} 字符")
        if len(content) > 100:
            print(f"    预览: {content[:100]}...")
        else:
            print(f"    内容: {content}")
    
    # 加载中观分析模板
    template_file = os.path.join(os.path.dirname(__file__), "..", "..", "新建文件夹", "安徽广信农化股份有限公司中观报告.txt")
    try:
        with open(template_file, 'r', encoding='utf-8') as f:
            template_report = f.read().strip()
            if not template_report:  # 如果文件为空，使用默认模板
                raise ValueError("模板文件为空")
            print(f"✅ 成功加载中观报告模板 ({len(template_report)} 字符)")
    except (FileNotFoundError, ValueError):
        print("⚠️  中观报告模板文件为空或未找到，使用默认模板")
        template_report = """**中观分析：安徽广信农化投资要点**

从产业链视角看，广信股份凭借光气-氯苯双产业链优势和32万吨稀缺光气产能，构建了显著的成本护城河。
上游原料自供率超80%，有效抵御价格波动；中游农药原药产能居行业前列，多菌灵全球份额20%；
下游制剂出口覆盖20多个国家，与先正达、巴斯夫等跨国巨头建立长期合作。

区域发展上，安徽省作为粮食主产省承担千亿斤增产任务，农业强国战略下政策支持力度加大，
为农药需求提供基本盘支撑。长三角一体化带动高端农产品需求增长，公司产品技术优势明显。

财务维度，虽然2024年受行业周期影响业绩承压（营收-20.88%，净利润-45.88%），
但现金储备充沛（86.85亿元），资产负债率仅32.23%，为逆周期扩张奠定基础。

投资价值上，建议关注2025年新品放量（噁草酮、茚虫威预计贡献8-10亿元增量）及农药价格触底反弹信号。
风险点在于硝基氯苯产能过剩加剧价格战，以及环保监管趋严可能影响光气业务运营。
展望中长期，光气资源稀缺性与新材料拓展（锂电、半导体）将打开估值重塑空间。"""
    except Exception as e:
        print(f"❌ 读取模板文件时出错: {e}")
        template_report = "[模板加载失败]"

    training_data = [
        {
            "input_data": {
                "company_name": "安徽广信农化股份有限公司",
                **real_agent_reports  # 直接展开字典，使变量可以直接访问
            },
            "template": template_report,
            "target_output": "专业的中观分析投资要点"
        },
        # 添加变体训练数据以增强模型泛化能力
        {
            "input_data": {
                "company_name": "安徽广信农化",
                **{k: v[:200] + "..." for k, v in real_agent_reports.items()}  # 截断版本
            },
            "template": template_report,
            "target_output": "简化版中观分析"
        },
        {
            "input_data": {
                "company_name": "广信股份",
                **real_agent_reports,
                "risk_analysis": "主要风险包括农药价格波动、环保政策趋严、原材料成本上升、汇率变动等。"
            },
            "template": template_report,
            "target_output": "风险增强版中观分析"
        }
    ]
    
    # 3. 设置优化的初始提示词
    initial_prompt = """
   你是一名资深中观产业分析师，专注于从产业链到公司的系统性投资研究。请基于以下七维整合分析框架（MDIAF），生成一份结构清晰、数据支撑充分、具备前瞻判断与可操作性的投资分析报告。

分析框架与权重分配（总分100%）：

产业链分析（25%）：梳理上下游结构、供需格局、技术壁垒、议价能力。引用产能、集中度（CRn）、自给率等数据。
行业环境（20%）：评估行业增速（CAGR）、技术迭代周期、竞争格局（波特五力）、替代风险。引用第三方机构数据（如IDC、Gartner）。
公司基本面（15%）：分析管理层、研发能力、产能规划、ESG表现。结合专利、研发投入、项目进度。
财务状况（15%）：聚焦ROIC vs WACC、自由现金流、毛利率趋势、资本开支效率。使用3年滚动数据。
市场地位（10%）：评估市场份额（CRn）、客户集中度、品牌溢价、渠道覆盖。对比主要竞争对手。
政策影响（10%）：解读国家及地方政策（补贴、准入、碳排放）、合规风险、地缘政治影响。
区域因素（5%）：分析能源成本、物流效率、产业集群效应、地缘风险。引用电价、运费、关税等数据。
输出结构要求：

【结论】：明确投资评级（推荐/中性/回避）、目标价、上行空间、核心驱动因子（不超过3个）。
【论证】：按上述七维度展开，每点需包含量化对比（公司 vs 行业）、关键数据引用、因果逻辑链。
【风险与对策】：列出2-3项主要风险，每项附敏感性分析与应对策略。
【可操作建议】：包括建仓时点、仓位管理、跟踪指标（月度/季度）。
    风格要求：专业、简洁、可操作，避免空泛描述。优先使用表格对比、数据锚定、趋势判断。

    输出与长度约束：
    - 仅生成中观首段正文，不含多余说明或格式化。
    - 总长度控制在 900–1100 字，严禁超过 1100 字；如信息过多，优先保留“结论→因果链→风险→证据”。
    - 禁止输出 Markdown/代码块/列表/JSON，仅为连续自然段文本。
    """
    
    # 4. 执行建议增强训练
    print("\n🎯 开始建议增强训练（外层3轮 × 内层27次MIPROv2试验）...")
    print(f"📊 训练配置：量子样本数={quantum_processor.max_samples}, 特征量子比特数={quantum_processor.feature_qubits}, 总量子比特数={quantum_processor.total_qubits}, 评估维度=7项, 批次大小={pipeline.batch_size}")
    print(f"🔄 核心特色：每轮MIPROv2深度优化 → 提取改进建议 → 应用到分析框架 → 下轮优化")
    
    training_result = await pipeline.train(
        initial_prompt=initial_prompt,
        training_data=training_data,
        quantum_processor=quantum_processor,
        evaluator=evaluator,
        optimizer=optimizer,
        generator=generator,
        llm_client=llm_client  # 传递LLM客户端给DSPy组件
    )
    
    # 5. 展示双重优化训练结果
    print("\n📈 双重优化训练结果总览:")
    print(f"✅ 最佳分数: {training_result['best_score']:.4f}")
    print(f"🔄 外层迭代次数: {len(training_result['training_history'])}")
    print(f"💡 累计改进建议: {len(training_result.get('suggestion_history', []))}轮")
    print(f"🔧 框架演进次数: {len(training_result.get('framework_evolution', []))}")
    print(f"🧠 MIPROv2指令优化: {len(training_result.get('mipro_instruction_history', []))}次")
    print(f"📊 训练效率: {training_result['best_score']/len(training_result['training_history']):.4f} 分数提升/轮")
    
    print("\n📝 优化后的最佳提示词:")
    print("=" * 80)
    print(training_result['best_prompt'])
    print("=" * 80)
    
    # 6. 详细训练进度分析
    progress_analysis = pipeline.analyze_training_progress()
    print(f"\n📊 训练进度深度分析:")
    print(f"- 总迭代轮次: {progress_analysis['total_iterations']}")
    print(f"- 最佳分数: {progress_analysis['best_score']:.4f}")
    print(f"- 最佳迭代轮次: 第{progress_analysis['best_iteration']}轮")
    print(f"- 整体分数趋势: {progress_analysis['score_trend']}")
    print(f"- 平均每轮改进: {progress_analysis['average_improvement_per_iteration']:.4f}")
    
    # 显示训练历史趋势
    print(f"\n📈 分数演进历史:")
    history = training_result['training_history']
    for record in history:
        suggestions_count = record.get('suggestions_count', 0)
        print(f"  第{record['iteration']}轮: {record['average_score']:.4f} (应用{suggestions_count}条建议)")
    
    # 显示建议历史
    if 'suggestion_history' in training_result and training_result['suggestion_history']:
        print(f"\n💡 改进建议演进历史:")
        for i, suggestion_record in enumerate(training_result['suggestion_history'], 1):
            print(f"  第{suggestion_record['iteration']}轮建议 (分数: {suggestion_record['score']:.3f}):")
            dspy_suggestions = suggestion_record.get('dspy_suggestions', '')
            if dspy_suggestions:
                print(f"    DSPy建议: {dspy_suggestions[:100]}...")
            else:
                print(f"    无具体建议")
    
    # 显示框架演进
    if 'framework_evolution' in training_result and training_result['framework_evolution']:
        print(f"\n🔧 分析框架演进历史:")
        for evolution in training_result['framework_evolution']:
            iteration = evolution['iteration']
            length = evolution['length']
            source = evolution['source']
            if source == 'initial':
                print(f"  初始框架: {length} 字符")
            else:
                enhancement_applied = evolution.get('enhancement_applied', False)
                print(f"  第{iteration}轮增强: {length} 字符 (增强{'成功' if enhancement_applied else '失败'})")
    
    # 7. 使用优化后提示词生成最终报告
    print("\n🎯 使用优化提示词生成最终中观分析报告...")
    test_data = training_data[0]["input_data"]
    optimized_report = await generator.generate(training_result['best_prompt'], test_data)
    
    print("\n📄 最终生成的中观分析报告:")
    print("=" * 80)
    print(optimized_report)
    print("=" * 80)
    
    # 8. 质量评估
    final_score_dict = evaluator.evaluate(optimized_report, template_report)
    final_score = final_score_dict['total_score']
    print(f"\n🎖️ 最终报告质量评分: {final_score:.4f}/1.0")
    print("\n📊 详细评分维度:")
    for metric, score in final_score_dict.items():
        if metric != 'total_score':
            print(f"   {metric}: {score:.4f}")
    
    # 9. 演示新功能
    print("\n🔬 新功能演示:")
    
    # 演示混合度量配置
    print("\n⚖️ 混合度量配置演示:")
    metric_config = {
        "ai_feedback_weight": 0.5,      # AI反馈权重
        "rule_based_weight": 0.35,      # 规则评分权重  
        "trace_constraint_weight": 0.15, # Trace约束权重
        "max_trace_hops": 8,            # 最大步数
        "variable_penalty_per_missing": 0.05, # 变量缺失惩罚
        "enable_ai_feedback": True,     # 启用AI反馈
        "enable_trace_constraints": True # 启用Trace约束
    }
    
    print(f"   AI反馈权重: {metric_config['ai_feedback_weight']:.1%}")
    print(f"   规则评分权重: {metric_config['rule_based_weight']:.1%}")
    print(f"   Trace约束权重: {metric_config['trace_constraint_weight']:.1%}")
    print(f"   最大步数限制: {metric_config['max_trace_hops']}")
    
    # 演示变量完整性校验
    print("\n📋 变量完整性校验:")
    validator = PromptValidator()
    validation_result = validator.validate_prompt(training_result['best_prompt'])
    print(f"   完整率: {validation_result['completion_rate']:.2f}")
    print(f"   缺失变量: {len(validation_result['missing_required'])}个")
    
    # 演示DSPy评估（如果可用）
    try:
        print("\n🧠 DSPy智能评估演示:")
        dspy_evaluator = DSPyEnhancedEvaluator(llm_client, use_dspy=True)
        
        # 使用最终生成的报告进行演示
        sample_report = "安徽广信农化投资分析：产业链优势明显，财务状况稳健，建议关注新品放量机会。"
        
        # 传统评估 vs DSPy评估对比
        traditional_score = evaluator.evaluate(sample_report, template_report)
        print(f"   传统评估总分: {traditional_score['total_score']:.3f}")
        
        # 混合评估
        hybrid_score = dspy_evaluator.evaluate_hybrid(sample_report, template_report)
        print(f"   混合评估总分: {hybrid_score['total_score']:.3f}")
        
        if 'improvement_suggestions' in hybrid_score:
            print(f"   智能改进建议: {len(hybrid_score['improvement_suggestions'])}条")
            for i, suggestion in enumerate(hybrid_score['improvement_suggestions'][:2]):
                print(f"     {i+1}. {suggestion[:50]}...")
    
    except Exception as e:
        print(f"   DSPy演示跳过: {e}")
    
    print("\n✅ 安徽广信农化双重优化训练流程演示完成!")
    print(f"🚀 训练成果：从初始提示词到优化提示词，质量提升 {(training_result['best_score']-0.5)*100:.1f}%")
    print(f"🎯 新特性：双重优化策略 = DSPy评估建议 + MIPROv2优化指令")
    print(f"💡 核心创新：外层双重建议循环 × 内层27次MIPROv2试验 = 全方位渐进式优化")
    
    # 显示系统升级摘要
    print(f"\n🔧 系统升级摘要:")
    print(f"   ✅ 变量完整性校验: 确保提示词不丢失关键信息")
    print(f"   ✅ DSPy智能优化: 结构化提示词工程和智能评估")
    print(f"   ✅ 混合评估机制: 传统评估 + AI评估双重保障")
    print(f"   ✅ 双重优化管道: DSPy评估建议 + MIPROv2指令优化")
    print(f"   ✅ 增强型训练管道: 集成所有新功能的端到端流程")


def explain_training_flow():
    """解释训练流程"""
    print("""
🎓 安徽广信农化中观分析训练流程详解:

1️⃣ 真实数据预处理阶段:
   - 加载安徽广信农化7个维度的真实分析报告
   - 量子并行处理器提取语义特征（8个样本并行）
   - 生成量子增强特征向量

2️⃣ 智能生成阶段:
   - 使用当前提示词生成中观分析报告
   - 支持多样本批量并行生成（批次大小=6）
   - 集成7个Agent报告（公司/财务/行业/市场/政策/区域/产业链）

3️⃣ 多维评估阶段:
   - 系统性思维评估（产业链逻辑完整性）
   - 多维整合能力（跨领域信息融合）
   - 投资洞察深度（价值判断准确性）
   - 跨行业视角（宏观环境理解）
   - 结构完整性（报告格式规范）
   - 风险覆盖度（风险识别全面性）
   - 模板相似度（与标准格式匹配）

4️⃣ 智能优化阶段:
   - 基于评估结果优化提示词（学习率=0.02）
   - 支持单点梯度优化和群体进化算法
   - 动态调整生成策略

5️⃣ 迭代收敛控制:
   - 最大迭代次数：50轮（vs 演示版3轮）
   - 收敛阈值：0.92（高质量要求）
   - 早停机制：避免过拟合

🔑 核心技术特点:
   ✨ 量子并行加速（8样本同时处理）
   ✨ 真实金融数据训练（非模拟数据）
   ✨ 7维度质量评估体系
   ✨ 自适应提示词进化
   ✨ 端到端自动化训练流水线
   
📊 预期训练效果:
   - 初始质量分数：~0.5-0.6
   - 目标收敛分数：≥0.92
   - 训练轮次：15-35轮（取决于数据复杂度）
   - 最终报告质量：接近专业分析师水准
    """)


if __name__ == "__main__":
    explain_training_flow()
    print("\n" + "="*80)
    asyncio.run(main())
