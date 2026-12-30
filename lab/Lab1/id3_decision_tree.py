import pandas as pd
import math
from collections import Counter
import sys

class Node:
    """决策树节点"""
    def __init__(self, feature=None, value=None, children=None, leaf_value=None, samples=0):
        self.feature = feature  # 分割特征
        self.value = value      # 分割值
        self.children = children if children is not None else {}  # 子节点
        self.leaf_value = leaf_value  # 叶节点值
        self.samples = samples  # 样本数
        
    def is_leaf(self):
        return self.leaf_value is not None

class ID3DecisionTree:
    """ID3决策树实现"""
    def __init__(self, prune_threshold=0):
        self.root = None
        self.prune_threshold = prune_threshold  # 剪枝阈值
        
    def entropy(self, y):
        if len(y) == 0:
            return 0
        
        counter = Counter(y)
        entropy = 0
        total = len(y)
        
        for count in counter.values():
            if count > 0:
                probability = count / total
                entropy -= probability * math.log2(probability)
                
        return entropy
    
    def information_gain(self, X, y, feature):
        # 计算原始熵
        original_entropy = self.entropy(y)
        
        # 按特征分组
        values = X[feature].unique()
        weighted_entropy = 0
        total_samples = len(y)
        
        for value in values:
            subset_y = y[X[feature] == value]
            weight = len(subset_y) / total_samples
            weighted_entropy += weight * self.entropy(subset_y)
            
        # 信息增益 = 原始熵 - 加权后的熵
        return original_entropy - weighted_entropy
    
    def find_best_feature(self, X, y, features):
        """
        找到最佳分割特征
        """
        best_feature = None
        best_gain = -1
        
        for feature in features:
            gain = self.information_gain(X, y, feature)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                
        return best_feature, best_gain
    
    def build_tree(self, X, y, features):
        """
        构建决策树
        """
        # 创建节点
        node = Node(samples=len(y))
        
        # 如果所有样本属于同一类别，创建叶节点
        if len(set(y)) == 1:
            node.leaf_value = y.iloc[0] if hasattr(y, 'iloc') else y[0]
            return node
        
        # 如果没有更多特征，创建叶节点
        if len(features) == 0:
            node.leaf_value = Counter(y).most_common(1)[0][0]
            return node
        
        # 找到最佳分割特征
        best_feature, best_gain = self.find_best_feature(X, y, features)
        
        # 如果信息增益为0或负数，创建叶节点
        if best_gain <= 0:
            node.leaf_value = Counter(y).most_common(1)[0][0]
            return node
        
        # 设置节点特征
        node.feature = best_feature
        
        # 为每个特征值创建子节点
        remaining_features = [f for f in features if f != best_feature]
        
        for value in X[best_feature].unique():
            # 获取子集
            subset_mask = X[best_feature] == value
            subset_X = X[subset_mask]
            subset_y = y[subset_mask]
            
            # 如果子集为空，创建叶节点
            if len(subset_y) == 0:
                node.children[value] = Node(leaf_value=Counter(y).most_common(1)[0][0], samples=0)
            else:
                # 递归构建子树
                node.children[value] = self.build_tree(subset_X, subset_y, remaining_features)
                
        return node
    
    def fit(self, X, y):
        """
        训练决策树
        """
        features = list(X.columns)
        self.root = self.build_tree(X, y, features)
        
        # 如果设置了剪枝阈值，则进行剪枝
        if self.prune_threshold > 0:
            self.prune(self.root)
    
    def _predict_single(self, sample, node):
        """
        预测单个样本
        """
        # 如果是叶节点，返回叶节点值
        if node.is_leaf():
            return node.leaf_value
        
        # 获取特征值
        feature_value = sample[node.feature]
        
        if feature_value not in node.children:
            # 找到该节点下最常见的叶节点值
            leaf_values = self._collect_leaf_values(node)
            return Counter(leaf_values).most_common(1)[0][0]
        
        # 递归预测子节点
        return self._predict_single(sample, node.children[feature_value])
    
    def _collect_leaf_values(self, node):
        """
        收集节点下的所有叶节点值
        """
        if node.is_leaf():
            return [node.leaf_value]
        
        values = []
        for child in node.children.values():
            values.extend(self._collect_leaf_values(child))
        return values
    
    def predict(self, X):
        """
        预测多个样本
        """
        return [self._predict_single(sample, self.root) for _, sample in X.iterrows()]
    
    def prune(self, node):
        """
        剪枝函数
        """

        if node.is_leaf():
            return node.leaf_value, node.samples
        
        # 递归剪枝所有子节点
        child_predictions = {}
        for value, child in node.children.items():
            child_predictions[value] = self.prune(child)
        
        # 收集该节点下所有样本的真实标签
        leaf_values = self._collect_leaf_values(node)
        if len(leaf_values) == 0:
            return None, 0
            
        # 找到最常见的类别作为叶节点值
        most_common_class = Counter(leaf_values).most_common(1)[0][0]
        leaf_error = len(leaf_values) - Counter(leaf_values)[most_common_class]
        
        # 计算子树的误差
        total_samples = sum(samples for _, (_, samples) in child_predictions.items())
        
        # 如果叶节点误差与子树误差差异不大，或者叶节点更简单，则剪枝
        if leaf_error <= self.prune_threshold or len(node.children) <= 1:
            # 执行剪枝
            node.feature = None
            node.children = {}
            node.leaf_value = most_common_class
            return most_common_class, total_samples
        
        return most_common_class, total_samples
    
    def print_tree(self, node=None, depth=0):
        """
        打印决策树
        """
        if node is None:
            node = self.root
            
        indent = "  " * depth
        if node.is_leaf():
            print(f"{indent}预测: {node.leaf_value} (样本数: {node.samples})")
        else:
            print(f"{indent}{node.feature} (样本数: {node.samples})")
            for value, child in node.children.items():
                print(f"{indent}  {node.feature}={value}")
                self.print_tree(child, depth + 2)

def load_data():
    """
    加载数据
    """
    # 读取训练数据
    train_df = pd.read_csv('train.csv')
    X_train = train_df.drop('weather', axis=1)
    y_train = train_df['weather']
    
    # 读取预测数据
    X_predict = pd.read_csv('predict.csv')
    
    return X_train, y_train, X_predict

def save_predictions_with_features(X_predict, predictions, filename='result.csv'):
    """
    保存预测结果，包含特征信息
    """
    result_df = X_predict.copy()
    result_df['weather'] = predictions
    result_df.to_csv(filename, index=False)
    print(f"预测结果已保存到 {filename}")

def main():
    """
    主函数
    """
    original_stdout = sys.stdout
    with open('output.txt', 'w', encoding='utf-8') as f:
        sys.stdout = f
        
        print("ID3决策树实验")
        print("=" * 50)
        
        # 加载数据
        print("1. 加载数据...")
        X_train, y_train, X_predict = load_data()
        print(f"训练集大小: {len(X_train)}")
        print(f"预测集大小: {len(X_predict)}")
        print()
        
        # 输出预测集的前四项
        print("预测集的前四项数据:")
        for i in range(min(4, len(X_predict))):
            sample = X_predict.iloc[i]
            features = [f"{col}={sample[col]}" for col in X_predict.columns]
            print(f"  样本 {i+1}: {', '.join(features)}")
        print()
        
        # 构建决策树
        print("2. 构建决策树...")
        tree = ID3DecisionTree()
        tree.fit(X_train, y_train)
        print("决策树构建完成!")
        print()
        
        # 打印决策树
        print("3. 决策树结构:")
        tree.print_tree()
        print()
        
        # 进行预测
        print("4. 进行预测...")
        predictions = tree.predict(X_predict)
        
        # 输出预测结果
        print("预测结果:")
        for i, pred in enumerate(predictions):
            print(f"  样本 {i+1}: {pred}")
        print()
        
        # 保存预测结果
        save_predictions_with_features(X_predict, predictions, 'result.csv')
        
        # 使用剪枝的决策树
        print("5. 使用剪枝后的决策树...")
        pruned_tree = ID3DecisionTree(prune_threshold=0.2)  # 设置剪枝阈值
        pruned_tree.fit(X_train, y_train)
        print("剪枝后决策树结构:")
        pruned_tree.print_tree()
        print()
        
        # 使用剪枝后的树进行预测
        pruned_predictions = pruned_tree.predict(X_predict)
        print("剪枝后预测结果:")
        for i, pred in enumerate(pruned_predictions):
            print(f"  样本 {i+1}: {pred}")
        print()
        
        # 保存剪枝后的预测结果
        save_predictions_with_features(X_predict, pruned_predictions, 'result_pruned.csv')
        
        print("实验完成!")
        
        # 恢复标准输出
        sys.stdout = original_stdout
    
    print("程序执行完成，结果已保存到 output.txt 文件中")

if __name__ == "__main__":
    main()