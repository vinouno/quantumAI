import matplotlib.pyplot as plt

plt.imshow(grad_history, cmap='viridis')
plt.xlabel('参数索引')
plt.ylabel('训练步数')
plt.colorbar(label='梯度值')