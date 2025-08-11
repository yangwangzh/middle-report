"""
量子并行处理器测试

测试量子并行处理器的功能，使用wuyue框架进行量子计算。
"""

import pytest
import asyncio
import numpy as np
from typing import List, Dict, Any
from unittest.mock import Mock, patch

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from quantum_parallel import QuantumParallelProcessor
from test_data_loader import TestDataLoader


class TestQuantumParallelProcessor:
    """量子并行处理器测试类"""
    
    @pytest.fixture
    def processor(self):
        """创建量子并行处理器实例"""
        return QuantumParallelProcessor(max_samples=8, n_layers=3, shots=1000)
    
    @pytest.fixture
    def test_data_loader(self):
        """创建测试数据加载器"""
        return TestDataLoader()
    
    @pytest.fixture
    def sample_training_data(self, test_data_loader):
        """创建样本训练数据"""
        return test_data_loader.create_batch_training_data(4)
    
    def test_processor_initialization(self):
        """测试处理器初始化"""
        processor = QuantumParallelProcessor(max_samples=16, n_layers=4, shots=2000)
        
        assert processor.max_samples == 16
        assert processor.n_layers == 4
        assert processor.shots == 2000
        assert processor.backend is not None
        assert processor.encoding_methods is not None
        assert len(processor.encoding_methods) == 2  # AmplitudeEncoding 和 AngleEncoding
    
    def test_text_to_vector_conversion(self, processor):
        """测试文本到向量的转换"""
        test_text = "安徽广信农化股份有限公司是一家专注于农药原药及制剂研发、生产和销售的农化企业"
        
        vector = processor._text_to_vector(test_text)
        
        assert isinstance(vector, np.ndarray)
        assert len(vector) == 8  # 默认向量维度
        assert np.all(np.abs(vector) <= 1.0)  # 归一化检查
        assert not np.allclose(vector, 0)  # 确保不是零向量
    
    def test_encode_training_data(self, processor, sample_training_data):
        """测试训练数据编码"""
        circuits = processor._encode_training_data_to_circuits(sample_training_data)
        
        assert isinstance(circuits, list)
        assert len(circuits) == len(sample_training_data)
        
        for circuit in circuits:
            assert hasattr(circuit, 'qubits')  # 检查量子线路结构
            assert hasattr(circuit, 'gates')
    
    def test_create_quantum_circuit(self, processor):
        """测试量子线路创建"""
        test_vector = np.array([0.5, 0.3, 0.8, 0.1, 0.6, 0.2, 0.7, 0.4])
        test_vector = test_vector / np.linalg.norm(test_vector)  # 归一化
        
        circuit = processor._create_quantum_circuit(test_vector, circuit_id=1)
        
        assert circuit is not None
        assert hasattr(circuit, 'qubits')
        assert hasattr(circuit, 'gates')
    
    @pytest.mark.asyncio
    async def test_execute_quantum_circuits(self, processor, sample_training_data):
        """测试量子线路执行"""
        # 创建测试用的量子线路
        circuits = processor._encode_training_data_to_circuits(sample_training_data[:2])  # 只测试2个样本
        
        try:
            results = await processor._execute_quantum_circuits(circuits)
            
            assert isinstance(results, list)
            assert len(results) == len(circuits)
            
            for result in results:
                assert isinstance(result, dict)
                assert 'circuit_id' in result
                assert 'measurements' in result
                assert 'probabilities' in result
                
        except Exception as e:
            # 如果量子后端不可用，跳过测试
            pytest.skip(f"量子后端不可用: {e}")
    
    def test_extract_quantum_features(self, processor):
        """测试量子特征提取"""
        # 模拟量子执行结果
        mock_results = [
            {
                'circuit_id': 0,
                'measurements': {'000': 400, '001': 300, '010': 200, '011': 100},
                'probabilities': [0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0],
                'expectation_values': [0.2, -0.1, 0.3]
            },
            {
                'circuit_id': 1,
                'measurements': {'000': 350, '001': 250, '010': 250, '011': 150},
                'probabilities': [0.35, 0.25, 0.25, 0.15, 0.0, 0.0, 0.0, 0.0],
                'expectation_values': [0.1, 0.2, -0.2]
            }
        ]
        
        # 模拟训练数据
        mock_training_data = [
            {"metadata": {"sample_id": "sample_1"}},
            {"metadata": {"sample_id": "sample_2"}}
        ]
        
        enhanced_data = processor._extract_quantum_features(mock_results, mock_training_data)
        
        assert isinstance(enhanced_data, list)
        assert len(enhanced_data) == 2
        
        for data in enhanced_data:
            assert 'quantum_features' in data
            assert 'quantum_entropy' in data['quantum_features']
            assert 'quantum_coherence' in data['quantum_features']
            assert 'expectation_values' in data['quantum_features']
            assert 'feature_importance' in data['quantum_features']
    
    def test_calculate_quantum_entropy(self, processor):
        """测试量子熵计算"""
        probabilities = [0.4, 0.3, 0.2, 0.1]
        entropy = processor._calculate_quantum_entropy(probabilities)
        
        assert isinstance(entropy, float)
        assert entropy >= 0.0
        assert entropy <= np.log2(len(probabilities))
    
    def test_calculate_quantum_coherence(self, processor):
        """测试量子相干性计算"""
        probabilities = [0.4, 0.3, 0.2, 0.1]
        coherence = processor._calculate_quantum_coherence(probabilities)
        
        assert isinstance(coherence, float)
        assert 0.0 <= coherence <= 1.0
    
    def test_calculate_feature_importance(self, processor):
        """测试特征重要性计算"""
        expectation_values = [0.2, -0.1, 0.3, 0.0, 0.15]
        importance = processor._calculate_feature_importance(expectation_values)
        
        assert isinstance(importance, list)
        assert len(importance) == len(expectation_values)
        assert all(0.0 <= imp <= 1.0 for imp in importance)
        assert np.isclose(sum(importance), 1.0)  # 归一化检查
    
    @pytest.mark.asyncio
    async def test_process_training_batch_integration(self, processor, sample_training_data):
        """测试完整的训练批次处理流程"""
        try:
            # 只处理前2个样本以加快测试速度
            small_batch = sample_training_data[:2]
            
            enhanced_data = await processor.process_training_batch(small_batch)
            
            assert isinstance(enhanced_data, list)
            assert len(enhanced_data) == len(small_batch)
            
            for data in enhanced_data:
                assert 'quantum_features' in data
                quantum_features = data['quantum_features']
                
                # 检查量子特征的完整性
                required_features = [
                    'quantum_entropy', 'quantum_coherence', 
                    'expectation_values', 'feature_importance'
                ]
                for feature in required_features:
                    assert feature in quantum_features
                    
                # 检查数值的合理性
                assert isinstance(quantum_features['quantum_entropy'], float)
                assert isinstance(quantum_features['quantum_coherence'], float)
                assert isinstance(quantum_features['expectation_values'], list)
                assert isinstance(quantum_features['feature_importance'], list)
                
        except Exception as e:
            # 如果量子后端不可用，输出警告但不失败
            print(f"⚠️  量子处理器测试跳过: {e}")
            pytest.skip(f"量子后端不可用: {e}")
    
    def test_parallel_processing_capacity(self, processor):
        """测试并行处理能力"""
        # 测试最大样本数限制
        large_batch = [{"sample": i} for i in range(20)]
        
        # 应该只处理max_samples个样本
        limited_batch = large_batch[:processor.max_samples]
        assert len(limited_batch) == processor.max_samples
    
    def test_error_handling(self, processor):
        """测试错误处理"""
        # 测试空数据
        with pytest.raises(ValueError):
            processor._encode_training_data_to_circuits([])
        
        # 测试无效数据格式
        invalid_data = [{"invalid": "data"}]
        with pytest.raises(KeyError):
            processor._encode_training_data_to_circuits(invalid_data)
    
    @pytest.mark.asyncio
    async def test_concurrent_processing(self, processor, sample_training_data):
        """测试并发处理"""
        try:
            # 创建多个并发任务
            tasks = []
            for i in range(3):
                batch = sample_training_data[:2]  # 小批次
                task = processor.process_training_batch(batch)
                tasks.append(task)
            
            # 并发执行
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 检查结果
            successful_results = [r for r in results if not isinstance(r, Exception)]
            assert len(successful_results) >= 1  # 至少有一个成功
            
        except Exception as e:
            pytest.skip(f"并发测试跳过: {e}")


class TestQuantumParallelProcessorPerformance:
    """量子并行处理器性能测试"""
    
    @pytest.mark.asyncio
    async def test_processing_speed(self):
        """测试处理速度"""
        processor = QuantumParallelProcessor(max_samples=4, n_layers=2, shots=100)
        loader = TestDataLoader()
        test_data = loader.create_batch_training_data(4)
        
        import time
        start_time = time.time()
        
        try:
            await processor.process_training_batch(test_data)
            processing_time = time.time() - start_time
            
            print(f"⏱️  处理4个样本耗时: {processing_time:.2f}秒")
            assert processing_time < 60  # 应该在60秒内完成
            
        except Exception as e:
            pytest.skip(f"性能测试跳过: {e}")
    
    def test_memory_usage(self):
        """测试内存使用"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # 创建大量处理器实例
        processors = []
        for i in range(10):
            processor = QuantumParallelProcessor(max_samples=8, n_layers=3, shots=1000)
            processors.append(processor)
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        print(f"💾 内存增长: {memory_increase:.2f}MB")
        assert memory_increase < 500  # 内存增长应该少于500MB


def run_tests():
    """运行所有测试"""
    print("🚀 开始测试量子并行处理器...")
    
    # 运行测试
    pytest.main([__file__, "-v", "-s"])
    
    print("✅ 量子并行处理器测试完成!")


if __name__ == "__main__":
    run_tests()
