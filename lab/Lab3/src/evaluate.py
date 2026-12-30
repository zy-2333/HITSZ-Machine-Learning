#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
模型评估脚本
使用验证集对训练好的模型进行评估，选择合适的评估指标评估模型
"""

import sys
import os
import time
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_preprocess import TextPreprocessor
from src.model import MultinomialNaiveBayes
import pickle


def evaluate_model():
    """
    评估模型主函数
    """
    print("=" * 50)
    print("开始评估模型...")
    start_time = time.time()
    
    # 加载预处理器和模型
    print("1. 加载预处理器...")
    with open("results/preprocessor.pkl", 'rb') as f:
        preprocessor = pickle.load(f)
    
    print("2. 加载模型...")
    model = MultinomialNaiveBayes.load("results/model.pkl")
    
    # 加载验证数据
    print("3. 加载验证数据...")
    dev_texts, dev_labels = preprocessor.load_data("data/dev.txt")
    # 为避免内存问题，只使用部分数据进行评估
    dev_texts = dev_texts[:20000]  # 使用前20000条数据
    dev_labels = dev_labels[:20000]
    print(f"   验证数据加载完成，共 {len(dev_texts)} 条数据")
    
    # 文本分词
    print("4. 文本分词...")
    tokenized_dev_texts = preprocessor.tokenize(dev_texts)
    print("   分词完成")
    
    # 文本转词袋表示
    print("5. 文本转词袋表示...")
    X_dev = preprocessor.texts_to_bow(tokenized_dev_texts)
    print(f"   特征矩阵形状: {X_dev.shape}")
    
    # 标签编码
    print("6. 标签编码...")
    # 使用训练时的标签映射
    y_dev = np.array([preprocessor.label_map[label] if label in preprocessor.label_map else -1 
                      for label in dev_labels])
    # 过滤掉未见过的标签
    valid_indices = y_dev != -1
    X_dev = X_dev[valid_indices]
    y_dev = y_dev[valid_indices]
    print(f"   标签编码完成，有效样本数: {len(y_dev)}")
    
    # 模型评估
    print("7. 模型评估...")
    accuracy = model.score(X_dev, y_dev)
    print(f"   模型准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    end_time = time.time()
    print(f"评估完成，总耗时: {end_time - start_time:.2f} 秒")
    print("=" * 50)
    
    return accuracy


def classify_test_data():
    """
    对测试数据进行分类
    """
    print("\n开始对测试数据进行分类...")
    start_time = time.time()
    
    # 加载预处理器和模型
    print("1. 加载预处理器...")
    with open("results/preprocessor.pkl", 'rb') as f:
        preprocessor = pickle.load(f)
    
    print("2. 加载模型...")
    model = MultinomialNaiveBayes.load("results/model.pkl")
    
    # 加载测试数据
    print("3. 加载测试数据...")
    test_texts, test_labels = preprocessor.load_data("data/test.txt")
    # 为避免内存问题，只使用部分数据进行分类
    test_texts = test_texts[:20000]  # 使用前20000条数据
    test_labels = test_labels[:20000] if test_labels else test_labels
    print(f"   测试数据加载完成，共 {len(test_texts)} 条数据")
    
    # 文本分词
    print("4. 文本分词...")
    tokenized_test_texts = preprocessor.tokenize(test_texts)
    print("   分词完成")
    
    # 文本转词袋表示
    print("5. 文本转词袋表示...")
    X_test = preprocessor.texts_to_bow(tokenized_test_texts)
    print(f"   特征矩阵形状: {X_test.shape}")
    
    # 模型预测
    print("6. 模型预测...")
    y_pred = model.predict(X_test)
    print("   预测完成")
    
    # 将数字标签转换回文字标签
    label_map_reverse = {v: k for k, v in preprocessor.label_map.items()}
    pred_labels = [label_map_reverse[idx] for idx in y_pred]
    
    # 计算测试集准确率（如果有标签的话）
    if test_labels and any(test_labels):
        y_test = np.array([preprocessor.label_map[label] if label in preprocessor.label_map else -1 
                          for label in test_labels])
        valid_indices = y_test != -1
        if np.sum(valid_indices) > 0:
            y_test = y_test[valid_indices]
            y_pred_filtered = y_pred[valid_indices]
            test_accuracy = np.mean(y_pred_filtered == y_test)
            print(f"   测试集准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        else:
            test_accuracy = None
            print("   测试集无有效标签，无法计算准确率")
    else:
        test_accuracy = None
        print("   测试集无标签，无法计算准确率")
    
    # 保存结果
    print("7. 保存结果...")
    with open("results/result.txt", "w", encoding="utf-8") as f:
        for text, pred_label in zip(test_texts, pred_labels):
            f.write(f"{text} {pred_label}\n")
    
    end_time = time.time()
    print(f"测试数据分类完成，总耗时: {end_time - start_time:.2f} 秒")
    print("=" * 50)
    
    return test_accuracy


def record_experiment_results(train_accuracy, dev_accuracy, test_accuracy=None):
    """
    记录实验结果到result.txt文件
    """
    print("\n记录实验结果...")
    with open("results/result.txt", "w", encoding="utf-8") as f:
        f.write("实验结果报告\n")
        f.write("=" * 50 + "\n")
        f.write(f"训练集准确率: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)\n")
        f.write(f"验证集准确率: {dev_accuracy:.4f} ({dev_accuracy*100:.2f}%)\n")
        if test_accuracy is not None:
            f.write(f"测试集准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
        f.write("=" * 50 + "\n")
    
    print("实验结果已记录到 results/result.txt")


if __name__ == "__main__":
    # 评估验证集
    accuracy = evaluate_model()
    
    # 对测试集进行分类
    classify_test_data()
    
    print(f"\n最终模型在验证集上的准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("=" * 50)