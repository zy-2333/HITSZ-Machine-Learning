#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
主程序文件
运行整个机器学习流程：训练模型、评估模型
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.train import train_model
from src.evaluate import evaluate_model, classify_test_data


def main():
    """
    主函数
    """
    print("机器学习实验三 - 文本分类")
    print("=" * 50)
    
    # 训练模型
    print("阶段 1/3: 模型训练")
    train_accuracy = train_model()
    
    # 评估验证集
    print("\n阶段 2/3: 验证集评估")
    val_accuracy = evaluate_model()
    
    # 评估测试集
    print("\n阶段 3/3: 测试集评估")
    test_accuracy = classify_test_data()
    
    # 输出最终结果
    print("\n" + "=" * 50)
    print("最终结果:")
    print(f"训练集准确率: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"验证集准确率: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    if test_accuracy is not None:
        print(f"测试集准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("=" * 50)


if __name__ == "__main__":
    main()