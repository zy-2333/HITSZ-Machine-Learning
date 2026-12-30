import numpy as np
import struct
import gzip
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
import os
from core import *

# 设置随机种子保证结果可复现
np.random.seed(42)

def load_mnist_images(filename):
    """加载MNIST图像数据"""
    with gzip.open(filename, 'rb') as f:
        # 读取文件头信息
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        # 读取图像数据
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num, rows * cols)
        return images

def load_mnist_labels(filename):
    """加载MNIST标签数据"""
    with gzip.open(filename, 'rb') as f:
        # 读取文件头信息
        magic, num = struct.unpack(">II", f.read(8))
        # 读取标签数据
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels

# 加载数据
print("正在加载数据...")
train_images = load_mnist_images('train-images-idx3-ubyte.gz')
train_labels = load_mnist_labels('train-labels-idx1-ubyte.gz')
test_images = load_mnist_images('t10k-images-idx3-ubyte.gz')
test_labels = load_mnist_labels('t10k-labels-idx1-ubyte.gz')

print(f"训练集大小: {train_images.shape}")
print(f"测试集大小: {test_images.shape}")

# 数据预处理
def preprocess_data(images, labels):
    """数据预处理"""
    # 归一化到0-1范围
    images = images.astype(np.float32) / 255.0
    # One-hot编码标签
    encoder = OneHotEncoder(sparse_output=False)
    labels_onehot = encoder.fit_transform(labels.reshape(-1, 1))
    return images, labels_onehot, labels

# 预处理训练集和测试集
X_train, y_train, original_train_labels = preprocess_data(train_images, train_labels)
X_test, y_test, original_test_labels = preprocess_data(test_images, test_labels)

# 划分训练集和验证集（55000训练，5000验证）
X_val = X_train[55000:]
y_val = y_train[55000:]
original_val_labels = original_train_labels[55000:]

X_train = X_train[:55000]
y_train = y_train[:55000]
original_train_labels = original_train_labels[:55000]

print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")

def data_augmentation(images, labels, augmentation_factor=2):
    """数据增广函数"""
    augmented_images = []
    augmented_labels = []
    
    for i in range(len(images)):
        # 原始图像
        img = images[i].reshape(28, 28)
        augmented_images.append(img.flatten())
        augmented_labels.append(labels[i])
        
        # 随机旋转
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-15, 15)
            # 简单的旋转模拟（这里使用scipy的旋转，如果没有安装可以跳过）
            try:
                from scipy.ndimage import rotate
                rotated = rotate(img.reshape(28, 28), angle, reshape=False)
                augmented_images.append(rotated.flatten())
                augmented_labels.append(labels[i])
            except:
                pass
        
        # 随机平移
        if np.random.rand() > 0.5 and len(augmented_images) < augmentation_factor * (i + 1):
            dx, dy = np.random.randint(-2, 3, 2)
            shifted = np.roll(img.reshape(28, 28), (dy, dx), axis=(0, 1))
            augmented_images.append(shifted.flatten())
            augmented_labels.append(labels[i])
    
    return np.array(augmented_images), np.array(augmented_labels)

# 可选的数据增广
use_augmentation = False  # 设为True启用数据增广
if use_augmentation:
    print("正在进行数据增广...")
    X_train_aug, y_train_aug = data_augmentation(X_train, y_train)
    print(f"增广后训练集大小: {X_train_aug.shape}")
else:
    X_train_aug, y_train_aug = X_train, y_train

    # 创建神经网络模型
input_size = 784  # 28x28像素
hidden_size = 128
output_size = 10   # 0-9数字

model = BPNeuralNetwork(input_size, hidden_size, output_size, learning_rate=0.1)

print("开始训练模型...")
# 训练模型
model.train(X_train_aug, y_train_aug, X_val, y_val, epochs=50, batch_size=64)

# 绘制训练过程
model.plot_training_history()

# 在测试集上评估模型
test_accuracy = model.accuracy(X_test, y_test)
print(f"测试集准确率: {test_accuracy:.4f}")

# 显示一些预测结果
def show_predictions(model, X, y, num_samples=10):
    """显示预测结果"""
    predictions = model.predict(X)
    true_labels = np.argmax(y, axis=1)
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(num_samples):
        img = X[i].reshape(28, 28)
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'True: {true_labels[i]}, Pred: {predictions[i]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

show_predictions(model, X_test, y_test)

# 计算混淆矩阵
from sklearn.metrics import confusion_matrix, classification_report

test_predictions = model.predict(X_test)
test_true_labels = np.argmax(y_test, axis=1)

print("\n混淆矩阵:")
print(confusion_matrix(test_true_labels, test_predictions))

print("\n分类报告:")
print(classification_report(test_true_labels, test_predictions))