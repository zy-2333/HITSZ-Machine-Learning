#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
数据预处理模块
加载和预处理数据集，确保数据格式正确并进行必要的预处理步骤
"""

import jieba
import numpy as np
from collections import Counter


class TextPreprocessor:
    """
    文本预处理类
    """
    
    def __init__(self, max_features=5000, max_len=100):
        """
        初始化预处理器
        
        Args:
            max_features (int): 最大特征数
            max_len (int): 序列最大长度
        """
        self.max_features = max_features
        self.max_len = max_len
        self.vocab = None
        self.label_map = None
    
    def load_data(self, file_path):
        """
        加载数据文件
        
        Args:
            file_path (str): 数据文件路径
            
        Returns:
            tuple: (texts, labels) 文本列表和标签列表
        """
        texts = []
        labels = []
        
        # 尝试不同的编码格式
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            label = parts[-1]
                            text = ' '.join(parts[:-1])
                            texts.append(text)
                            labels.append(label)
                print(f"使用 {encoding} 编码成功加载数据: {len(texts)} 条")
                break
            except UnicodeDecodeError:
                texts.clear()
                labels.clear()
                continue
        
        return texts, labels
    
    def load_data_in_batches(self, file_path, batch_size=10000):
        """
        分批加载数据文件
        
        Args:
            file_path (str): 数据文件路径
            batch_size (int): 批次大小
            
        Yields:
            tuple: (texts, labels) 文本列表和标签列表
        """
        # 尝试不同的编码格式
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        selected_encoding = None
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    f.readline()  # 测试读取一行
                selected_encoding = encoding
                break
            except UnicodeDecodeError:
                continue
        
        if selected_encoding is None:
            raise UnicodeDecodeError("无法使用任何支持的编码格式读取文件")
        
        batch_texts = []
        batch_labels = []
        count = 0
        
        with open(file_path, 'r', encoding=selected_encoding) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    label = parts[-1]
                    text = ' '.join(parts[:-1])
                    batch_texts.append(text)
                    batch_labels.append(label)
                    count += 1
                    
                    if count % batch_size == 0:
                        yield batch_texts, batch_labels
                        batch_texts = []
                        batch_labels = []
            
            # 处理最后一个不完整的批次
            if batch_texts:
                yield batch_texts, batch_labels
    
    def tokenize(self, texts):
        """
        对文本进行分词
        
        Args:
            texts (list): 文本列表
            
        Returns:
            list: 分词后的文本列表
        """
        tokenized_texts = []
        for text in texts:
            # 使用jieba进行中文分词
            words = list(jieba.cut(text))
            tokenized_texts.append(words)
        
        return tokenized_texts
    
    def build_vocab(self, tokenized_texts):
        """
        构建词汇表
        
        Args:
            tokenized_texts (list): 分词后的文本列表
            
        Returns:
            dict: 词汇表
        """
        # 统计词频
        word_count = Counter()
        for words in tokenized_texts:
            word_count.update(words)
        
        # 获取高频词
        most_common_words = word_count.most_common(self.max_features - 1)
        
        # 构建词汇表 (0 保留给未知词)
        vocab = {word: idx + 1 for idx, (word, _) in enumerate(most_common_words)}
        vocab['<UNK>'] = 0  # 未知词
        
        self.vocab = vocab
        return vocab
    
    def build_vocab_from_batches(self, file_path, batch_size=10000):
        """
        从批量数据中构建词汇表
        
        Args:
            file_path (str): 数据文件路径
            batch_size (int): 批次大小
            
        Returns:
            dict: 词汇表
        """
        # 统计词频
        word_count = Counter()
        
        # 分批处理数据以节省内存
        for batch_texts, _ in self.load_data_in_batches(file_path, batch_size):
            # 文本分词
            tokenized_batch_texts = self.tokenize(batch_texts)
            
            # 更新词频统计
            for words in tokenized_batch_texts:
                word_count.update(words)
        
        # 获取高频词
        most_common_words = word_count.most_common(self.max_features - 1)
        
        # 构建词汇表 (0 保留给未知词)
        vocab = {word: idx + 1 for idx, (word, _) in enumerate(most_common_words)}
        vocab['<UNK>'] = 0  # 未知词
        
        self.vocab = vocab
        return vocab
    
    def texts_to_sequences(self, tokenized_texts):
        """
        将分词后的文本转换为序列（词索引）
        
        Args:
            tokenized_texts (list): 分词后的文本列表
            
        Returns:
            list: 序列列表
        """
        sequences = []
        for words in tokenized_texts:
            sequence = [self.vocab.get(word, 0) for word in words]
            sequences.append(sequence)
        
        return sequences
    
    def texts_to_bow(self, tokenized_texts):
        """
        将分词后的文本转换为词袋表示（词频）
        
        Args:
            tokenized_texts (list): 分词后的文本列表
            
        Returns:
            np.array: 词袋表示的特征矩阵 (样本数, 词汇表大小)
        """
        n_samples = len(tokenized_texts)
        vocab_size = len(self.vocab)
        bow_matrix = np.zeros((n_samples, vocab_size), dtype=int)
        
        for i, words in enumerate(tokenized_texts):
            word_count = Counter(words)
            for word, count in word_count.items():
                if word in self.vocab:
                    word_idx = self.vocab[word]
                    bow_matrix[i, word_idx] = count
        
        return bow_matrix
    
    def pad_sequences(self, sequences):
        """
        填充序列到固定长度
        
        Args:
            sequences (list): 序列列表
            
        Returns:
            np.array: 填充后的序列数组
        """
        padded_sequences = np.zeros((len(sequences), self.max_len), dtype=int)
        for i, seq in enumerate(sequences):
            if len(seq) > self.max_len:
                padded_sequences[i] = seq[:self.max_len]
            else:
                padded_sequences[i, :len(seq)] = seq
        
        return padded_sequences
    
    def encode_labels(self, labels):
        """
        编码标签
        
        Args:
            labels (list): 标签列表
            
        Returns:
            tuple: (encoded_labels, label_map) 编码后的标签和标签映射
        """
        if self.label_map is None:
            unique_labels = list(set(labels))
            self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
        
        encoded_labels = [self.label_map[label] for label in labels]
        return np.array(encoded_labels), self.label_map
    
    def get_label_map(self):
        """
        获取标签映射
        
        Returns:
            dict: 标签映射
        """
        return self.label_map
    
    def get_vocab(self):
        """
        获取词汇表
        
        Returns:
            dict: 词汇表
        """
        return self.vocab


def preprocess_data(file_path, max_features=5000, max_len=100):
    """
    预处理数据的便捷函数
    
    Args:
        file_path (str): 数据文件路径
        max_features (int): 最大特征数
        max_len (int): 序列最大长度
        
    Returns:
        tuple: (X, y, preprocessor) 特征矩阵、标签数组和预处理器
    """
    # 初始化预处理器
    preprocessor = TextPreprocessor(max_features, max_len)
    
    # 加载数据
    texts, labels = preprocessor.load_data(file_path)
    
    # 文本分词
    tokenized_texts = preprocessor.tokenize(texts)
    
    # 构建词汇表
    vocab = preprocessor.build_vocab(tokenized_texts)
    
    # 文本转词袋表示
    X = preprocessor.texts_to_bow(tokenized_texts)
    
    # 标签编码
    y, label_map = preprocessor.encode_labels(labels)
    
    return X, y, preprocessor


if __name__ == "__main__":
    print("数据预处理模块")
    print("可用类: TextPreprocessor")
    print("可用函数: preprocess_data")