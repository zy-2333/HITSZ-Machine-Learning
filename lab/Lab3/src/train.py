#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
模型训练脚本
使用训练集数据训练分类模型，并更新模型的参数以获得较好的性能
"""

import sys
import os
import time
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_preprocess import TextPreprocessor
from src.model import MultinomialNaiveBayes


def train_model():
    """
    训练模型主函数
    """
    print("=" * 50)
    print("开始训练模型...")
    start_time = time.time()
    
    # 初始化预处理器
    print("1. 初始化预处理器...")
    preprocessor = TextPreprocessor(max_features=10000)  # 增加特征维度从5000到10000
    
    # 构建词汇表（使用批处理方式以节省内存）
    print("2. 构建词汇表...")
    vocab = preprocessor.build_vocab_from_batches("data/train.txt")
    print(f"   词汇表构建完成，词汇量: {len(vocab)}")
    
    # 初始化模型
    print("3. 初始化模型...")
    model = MultinomialNaiveBayes(alpha=0.1)
    
    # 批处理训练模型
    print("4. 批处理训练模型...")
    batch_count = 0
    first_batch = True
    total_samples = 0
    
    # 首先计算总批次数以用于进度条
    print("   计算数据总量...")
    total_batches = sum(1 for _ in preprocessor.load_data_in_batches("data/train.txt", batch_size=10000))
    print(f"   总批次数: {total_batches}")
    
    # 重新开始批处理训练并显示进度条
    for batch_texts, batch_labels in preprocessor.load_data_in_batches("data/train.txt", batch_size=10000):
        batch_count += 1
        progress = batch_count / total_batches * 100
        print(f"   处理批次 {batch_count}/{total_batches} ({progress:.1f}%)，包含 {len(batch_texts)} 条数据...")
        
        # 文本分词
        tokenized_train_texts = preprocessor.tokenize(batch_texts)
        
        # 文本转词袋表示
        X_train = preprocessor.texts_to_bow(tokenized_train_texts)
        
        # 标签编码
        y_train, label_map = preprocessor.encode_labels(batch_labels)
        
        # 增量训练模型
        if first_batch:
            model.partial_fit(X_train, y_train)
            first_batch = False
        else:
            model.partial_fit(X_train, y_train, classes=model.classes_)
            
        total_samples += len(batch_texts)
    
    print(f"   模型训练完成，共处理 {batch_count} 个批次，{total_samples} 条数据")
    
    # 评估模型在部分训练集上的表现
    print("5. 评估模型...")
    # 加载少量数据用于评估
    eval_texts, eval_labels = preprocessor.load_data("data/train.txt")
    eval_texts = eval_texts[:10000]  # 使用前10000条数据进行评估
    eval_labels = eval_labels[:10000]
    
    # 预处理评估数据
    tokenized_eval_texts = preprocessor.tokenize(eval_texts)
    X_eval = preprocessor.texts_to_bow(tokenized_eval_texts)
    y_eval, _ = preprocessor.encode_labels(eval_labels)
    
    train_accuracy = model.score(X_eval, y_eval)
    print(f"    训练集准确率: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    
    # 保存模型
    print("6. 保存模型...")
    model.save("results/model.pkl")
    
    # 保存预处理器
    print("7. 保存预处理器...")
    import pickle
    with open("results/preprocessor.pkl", 'wb') as f:
        pickle.dump(preprocessor, f)
    
    end_time = time.time()
    print(f"训练完成，总耗时: {end_time - start_time:.2f} 秒")
    print("=" * 50)
    
    # 返回训练准确率，用于记录到result.txt
    return train_accuracy


if __name__ == "__main__":
    train_model()