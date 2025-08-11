"""
中观分析报告生成系统安装脚本
"""

from setuptools import setup, find_packages

setup(
    name="macro_analysis_generator",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        line.strip() for line in open('requirements.txt') 
        if line.strip() and not line.startswith('#')
    ],
    author="五岳编程框架团队",
    author_email="",
    description="一个基于量子并行处理和提示词优化的中观分析报告生成系统",
    long_description=open('README.md', encoding='utf-8').read(),
    long_description_content_type="text/markdown",
    url="",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.9',
)
