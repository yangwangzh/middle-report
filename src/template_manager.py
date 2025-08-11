"""
模板管理器

用于管理和加载中观分析报告模板，支持多种模板类型和动态选择。
"""

import os
import json
import yaml
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class TemplateManager:
    """
    模板管理器
    管理和加载中观分析报告模板，支持多种模板类型和动态选择。
    """
    def __init__(self, template_dir: str = "data/templates"):
        """
        初始化模板管理器
        
        Args:
            template_dir: 模板目录路径
        """
        self.template_dir = template_dir
        self.templates: Dict[str, Dict[str, Any]] = {}
        self._load_templates()

    def _load_templates(self) -> None:
        """加载模板目录中的所有模板"""
        if not os.path.exists(self.template_dir):
            logger.warning(f"模板目录 {self.template_dir} 不存在，创建空目录")
            os.makedirs(self.template_dir, exist_ok=True)
            return
        
        for filename in os.listdir(self.template_dir):
            if filename.endswith(('.json', '.yaml', '.yml', '.txt')):
                filepath = os.path.join(self.template_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        if filename.endswith('.json'):
                            template_data = json.load(f)
                        elif filename.endswith(('.yaml', '.yml')):
                            template_data = yaml.safe_load(f)
                        else:  # txt
                            template_data = {'content': f.read()}
                        
                        template_id = filename.rsplit('.', 1)[0]
                        self.templates[template_id] = template_data
                        logger.info(f"加载模板: {template_id}")
                except Exception as e:
                    logger.error(f"加载模板 {filename} 失败: {e}")

    def get_template(self, template_id: str) -> Optional[Dict[str, Any]]:
        """
        获取指定模板
        
        Args:
            template_id: 模板ID
        
        Returns:
            模板数据，如果不存在则返回None
        """
        return self.templates.get(template_id)

    def get_template_content(self, template_id: str) -> Optional[str]:
        """
        获取指定模板的内容
        
        Args:
            template_id: 模板ID
        
        Returns:
            模板内容，如果不存在则返回None
        """
        template = self.get_template(template_id)
        if template is None:
            return None
        return template.get('content', str(template))

    def list_templates(self) -> List[str]:
        """
        列出所有可用模板ID
        
        Returns:
            模板ID列表
        """
        return list(self.templates.keys())

    def add_template(self, template_id: str, template_data: Dict[str, Any], save: bool = True) -> None:
        """
        添加新模板
        
        Args:
            template_id: 模板ID
            template_data: 模板数据
            save: 是否保存到文件
        """
        self.templates[template_id] = template_data
        if save:
            filepath = os.path.join(self.template_dir, f"{template_id}.json")
            try:
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(template_data, f, ensure_ascii=False, indent=2)
                logger.info(f"保存模板: {template_id}")
            except Exception as e:
                logger.error(f"保存模板 {template_id} 失败: {e}")

    def select_best_template(self, report_context: Dict[str, Any]) -> Optional[str]:
        """
        根据报告上下文选择最佳模板
        
        Args:
            report_context: 报告上下文，包含行业、公司等信息
        
        Returns:
            最佳模板ID，如果没有合适的则返回None
        """
        if not self.templates:
            return None
        
        industry = report_context.get('industry', '').lower()
        for template_id, template in self.templates.items():
            if 'metadata' in template and 'industry' in template['metadata']:
                if template['metadata']['industry'].lower() == industry:
                    return template_id
        
        # 如果没有行业匹配，返回第一个模板
        return next(iter(self.templates.keys()), None)
