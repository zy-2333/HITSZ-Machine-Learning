#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
朴素贝叶斯分类模型
实现多项式朴素贝叶斯分类器，用于文本分类任务
"""

import numpy as np
import pickle


class MultinomialNaiveBayes:
    """
    多项式朴素贝叶斯分类器
    """
    
    def __init__(self, alpha=1.0):
        """
        初始化多项式朴素贝叶斯分类器
        
        Args:
            alpha (float): 拉普拉斯平滑参数
        """
        self.alpha = alpha
        self.class_log_prior_ = None  # 类别先验概率的对数
        self.feature_log_prob_ = None  # 特征条件概率的对数
        self.classes_ = None  # 类别列表
        self.n_features_ = None  # 特征数量
        # 用于增量训练的中间变量
        self.class_count_ = None
        self.feature_count_ = None

    def fit(self, X, y):
        """
        训练模型
        
        Args:
            X (np.array): 训练特征矩阵 (样本数, 特征数)
            y (np.array): 训练标签数组 (样本数,)
        """
        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)
        self.n_features_ = n_features
        
        n_classes = len(self.classes_)
        
        # 计算类别先验概率的对数
        self.class_log_prior_ = np.zeros(n_classes)
        for i, cls in enumerate(self.classes_):
            cls_count = np.sum(y == cls)
            # 使用拉普拉斯平滑
            self.class_log_prior_[i] = np.log((cls_count + self.alpha) / 
                                            (n_samples + n_classes * self.alpha))
        
        # 计算特征条件概率的对数
        self.feature_log_prob_ = np.zeros((n_classes, n_features))
        for i, cls in enumerate(self.classes_):
            # 获取当前类别的样本
            cls_indices = (y == cls)
            cls_X = X[cls_indices]
            
            # 计算每个特征在当前类别下的词频总和
            feature_count = np.sum(cls_X, axis=0)
            total_count = np.sum(feature_count)
            
            # 计算特征条件概率的对数（使用拉普拉斯平滑）
            self.feature_log_prob_[i] = np.log((feature_count + self.alpha) / 
                                             (total_count + n_features * self.alpha))

    def partial_fit(self, X, y, classes=None):
        """
        增量训练模型（用于批处理训练）
        
        Args:
            X (np.array): 训练特征矩阵 (样本数, 特征数)
            y (np.array): 训练标签数组 (样本数,)
            classes (np.array): 所有可能的类别列表
        """
        # 获取特征数量
        n_features = X.shape[1]
        
        # 如果是第一次训练
        if self.classes_ is None:
            if classes is None:
                classes = np.unique(y)
            self.classes_ = np.array(classes)
            n_classes = len(self.classes_)
            self.n_features_ = n_features
            
            # 初始化参数
            self.class_count_ = np.zeros(n_classes)
            self.feature_count_ = np.zeros((n_classes, n_features))
            # 初始化概率矩阵
            self.class_log_prior_ = np.zeros(n_classes)
            self.feature_log_prob_ = np.zeros((n_classes, n_features))
        else:
            n_classes = len(self.classes_)
            # 确保特征数量一致
            if self.n_features_ != n_features:
                raise ValueError("特征数量与模型初始化时不一致")
            
        # 更新类别计数
        for i, cls in enumerate(self.classes_):
            self.class_count_[i] += np.sum(y == cls)
            
        # 更新特征计数
        for i, cls in enumerate(self.classes_):
            cls_indices = (y == cls)
            if np.any(cls_indices):  # 只有当存在该类别的样本时才更新
                cls_X = X[cls_indices]
                self.feature_count_[i] += np.sum(cls_X, axis=0)
        
        # 计算类别先验概率的对数
        total_samples = np.sum(self.class_count_)
        # 避免除零错误
        if total_samples > 0:
            self.class_log_prior_ = np.log(self.class_count_ / total_samples)
        else:
            self.class_log_prior_ = np.log(np.ones(n_classes) / n_classes)
        
        # 计算特征条件概率的对数
        for i in range(n_classes):
            total_count = np.sum(self.feature_count_[i])
            # 避免除零错误
            if total_count > 0:
                self.feature_log_prob_[i] = np.log((self.feature_count_[i] + self.alpha) / 
                                                 (total_count + n_features * self.alpha))
            else:
                self.feature_log_prob_[i] = np.log(np.ones(n_features) / n_features)

    def predict_log_proba(self, X):
        """
        预测对数概率
        
        Args:
            X (np.array): 测试特征矩阵 (样本数, 特征数)
            
        Returns:
            np.array: 预测对数概率矩阵 (样本数, 类别数)
        """
        # 计算每个样本在各类别下的对数概率
        return X.dot(self.feature_log_prob_.T) + self.class_log_prior_

    def predict_proba(self, X):
        """
        预测概率
        
        Args:
            X (np.array): 测试特征矩阵 (样本数, 特征数)
            
        Returns:
            np.array: 预测概率矩阵 (样本数, 类别数)
        """
        # 计算对数概率
        log_proba = self.predict_log_proba(X)
        
        # 归一化概率（防止数值溢出）
        log_proba_max = np.max(log_proba, axis=1, keepdims=True)
        log_proba_shifted = log_proba - log_proba_max
        proba = np.exp(log_proba_shifted)
        proba_sum = np.sum(proba, axis=1, keepdims=True)
        
        # 避免除零错误
        proba_sum = np.where(proba_sum == 0, 1, proba_sum)
        
        return proba / proba_sum

    def predict(self, X):
        """
        预测类别
        
        Args:
            X (np.array): 测试特征矩阵 (样本数, 特征数)
            
        Returns:
            np.array: 预测标签数组 (样本数,)
        """
        # 找到对数概率最大的类别
        log_proba = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_proba, axis=1)]

    def score(self, X, y):
        """
        计算准确率
        
        Args:
            X (np.array): 测试特征矩阵 (样本数, 特征数)
            y (np.array): 真实标签数组 (样本数,)
            
        Returns:
            float: 准确率
        """
        return np.mean(self.predict(X) == y)
    
    def score_batches(self, X_batches, y_batches):
        """
        批处理计算准确率（用于大型测试集）
        
        Args:
            X_batches (generator): 测试特征矩阵的批次生成器
            y_batches (generator): 真实标签数组的批次生成器
            
        Returns:
            float: 准确率
        """
        correct = 0
        total = 0
        
        for X_batch, y_batch in zip(X_batches, y_batches):
            predictions = self.predict(X_batch)
            correct += np.sum(predictions == y_batch)
            total += len(y_batch)
            
        return correct / total if total > 0 else 0.0

    def save(self, filepath):
        """
        保存模型
        
        Args:
            filepath (str): 模型保存路径
        """
        model_data = {
            'alpha': self.alpha,
            'class_log_prior_': self.class_log_prior_,
            'feature_log_prob_': self.feature_log_prob_,
            'classes_': self.classes_,
            'n_features_': self.n_features_,
            'class_count_': self.class_count_,
            'feature_count_': self.feature_count_
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    @classmethod
    def load(cls, filepath):
        """
        加载模型
        
        Args:
            filepath (str): 模型保存路径
            
        Returns:
            MultinomialNaiveBayes: 加载的模型
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        classifier = cls(alpha=model_data['alpha'])
        classifier.class_log_prior_ = model_data['class_log_prior_']
        classifier.feature_log_prob_ = model_data['feature_log_prob_']
        classifier.classes_ = model_data['classes_']
        classifier.n_features_ = model_data['n_features_']
        classifier.class_count_ = model_data.get('class_count_', None)
        classifier.feature_count_ = model_data.get('feature_count_', None)
        
        return classifier