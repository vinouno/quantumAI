import pennylane as qml
from pennylane import numpy as np
from pennylane.optimize import AdamOptimizer
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

# 超参数配置
np.random.seed(42)
N_SAMPLES = 200  # 总样本量
TEST_SIZE = 0.3  # 测试集比例    
N_EPOCHS = 100  # 训练轮次
LEARNING_RATE = 0.05  # 学习率
BATCH_SIZE = 20  # 批处理大小


# 生成合成数据集
def generate_data(n_samples):
    X, y = make_moons(n_samples=n_samples, noise=0.15)
    y = y * 2 - 1
    return X, y

X, y = generate_data(N_SAMPLES)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE)

# 数据预处理（归一化）
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
X_train = (X_train - np.array([x_min, y_min])) / np.array([x_max - x_min, y_max - y_min])
X_test = (X_test - np.array([x_min, y_min])) / np.array([x_max - x_min, y_max - y_min])

# 量子设备配置
dev = qml.device("default.qubit", wires=2)


# 增强型量子电路
@qml.qnode(dev)
def quantum_circuit(inputs, weights):
    # 数据编码层
    qml.RX(inputs[0] * np.pi, wires=0)
    qml.RY(inputs[1] * np.pi, wires=1)

    # 第一参数化层
    qml.RZ(weights[0], wires=0)
    qml.CNOT(wires=[0, 1])
    qml.RY(weights[1], wires=1)

    # 第二参数化层
    qml.RZ(weights[2], wires=1)
    qml.CNOT(wires=[1, 0])
    qml.RX(weights[3], wires=0)

    # 第三参数化层
    qml.CRY(weights[4], wires=[0, 1])

    return qml.expval(qml.PauliZ(1))


# 初始化参数（增加参数数量）
weights = np.random.randn(5) * 0.5  # 使用随机初始化
weights = np.array(weights, requires_grad=True)


# 改进的损失函数（带L2正则化）
def loss(weights, lambda_reg=0.01):
    batch_idx = np.random.randint(0, len(X_train), (BATCH_SIZE,))
    X_batch = X_train[batch_idx]
    y_batch = y_train[batch_idx]

    predictions = [quantum_circuit(x, weights) for x in X_batch]
    mse = sum((y_batch[i] - predictions[i]) ** 2 for i in range(BATCH_SIZE))
    regularization = lambda_reg * np.sum(weights ** 2)
    return mse / BATCH_SIZE + regularization


# 训练过程记录
train_loss = []
test_acc = []

# 训练循环优化
opt = AdamOptimizer(LEARNING_RATE)
for epoch in range(N_EPOCHS):
    # 参数更新
    weights, cost = opt.step_and_cost(lambda w: loss(w), weights)

    # 记录训练损失
    train_loss.append(cost)

    # 每10轮计算测试集准确率
    if epoch % 10 == 0:
        predictions = [quantum_circuit(x, weights) for x in X_test]
        accuracy = np.mean(np.sign(predictions) == y_test)
        test_acc.append(accuracy)
        print(f"Epoch {epoch}: Loss = {cost:.4f}, Test Acc = {accuracy:.2f}")

plt.figure(figsize=(18, 6), dpi=100)
plt.rcParams.update({'font.size': 12, 'font.family': 'Arial'})

# 1. 损失曲线增强
plt.subplot(131)
plt.plot(train_loss, 'b-', lw=1.5, label='Training Loss')
plt.grid(True, alpha=0.3)
plt.gca().set_facecolor('#f5f5f5')  # 设置背景色
plt.xlabel('Epoch', fontsize=12, labelpad=10)
plt.ylabel('Loss', fontsize=12, labelpad=10)
plt.title('Training Dynamics', fontsize=14, pad=20)
plt.legend(framealpha=0.9)

# 2. 准确率曲线优化
plt.subplot(132)
epoch_points = np.linspace(0, N_EPOCHS, len(test_acc))
plt.plot(epoch_points, test_acc, 'r-o', lw=1.5, markersize=6,
         markeredgecolor='w', label='Test Accuracy')
plt.ylim(0.4, 1.05)
plt.grid(True, alpha=0.3)
plt.gca().set_facecolor('#f5f5f5')
plt.xlabel('Epoch', fontsize=12, labelpad=10)
plt.ylabel('Accuracy', fontsize=12, labelpad=10)
plt.title('Model Performance', fontsize=14, pad=20)
plt.legend(framealpha=0.9)

# 3. 决策边界可视化增强
plt.subplot(133)
# 提高网格分辨率
xx, yy = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
Z = np.array([quantum_circuit(np.array([x, y]), weights) for x, y in zip(xx.ravel(), yy.ravel())])
Z = Z.reshape(xx.shape)

# 使用连续颜色映射
contour = plt.contourf(xx, yy, Z, levels=20, cmap='coolwarm', alpha=0.8)
plt.colorbar(contour, label='Model Confidence')

# 改进散点图显示
scatter = plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train,
                      cmap='coolwarm', edgecolors='w', s=50, linewidths=0.8)
plt.title('Decision Boundary', fontsize=14, pad=20)
plt.xlabel('Feature 1', fontsize=12, labelpad=10)
plt.ylabel('Feature 2', fontsize=12, labelpad=10)

# 图形整体优化
plt.tight_layout(pad=3)
plt.savefig('quantum_training_results.png', bbox_inches='tight', dpi=150)
plt.show()
