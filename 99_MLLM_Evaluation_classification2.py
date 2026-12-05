import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 示例数据（占位）
# 假设您已获取PCA降维后的特征（n_samples, n_features）和标签
# 示例数据
# X_pca = np.load("your_pca_features.npy")  # 形状: (n_samples, 64)
# y = np.load("your_labels.npy")            # 形状: (n_samples,)
X_pca = np.random.randn(1000, 64)  # 1000个样本，64维PCA特征（示例）
y = np.random.randint(0, 10, 1000)  # 10个类别标签（示例）
# 示例数据结束

# 步骤1: 自动确定PCA降维维度（保留95%方差）
pca = PCA(n_components=0.95)
X_reduced = pca.fit_transform(X_pca)
print(f"PCA降维维度: {X_reduced.shape[1]} (保留95%方差)")

# 步骤2: 计算类间/类内距离比值
def calculate_ratio(X, y):
    """计算类间/类内距离比值（类间距离 / 类内距离）"""
    class_centers = np.array([X[y == i].mean(axis=0) for i in np.unique(y)])
    # 类间距离: 所有类对之间的平均欧氏距离
    inter_dist = np.mean([np.linalg.norm(class_centers[i] - class_centers[j])
                         for i in range(len(class_centers)) for j in range(i+1, len(class_centers))])
    # 类内距离: 每个类内样本到中心的平均距离
    intra_dist = np.mean([np.linalg.norm(X[y == i] - class_centers[i], axis=1).mean()
                         for i in np.unique(y)])
    return inter_dist / intra_dist

ratio = calculate_ratio(X_reduced, y)

# 步骤3: 计算PCA降维后线性分类准确率
X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=42)
clf = SVC(kernel='linear', C=1, probability=False)
clf.fit(X_train, y_train)
acc = accuracy_score(y_test, clf.predict(X_test))

# 输出结果
print("\n分类任务定量指标:")
print(f"类间/类内距离比值: {ratio:.4f}")
print(f"PCA降维后线性分类准确率: {acc:.4f}")
print(f"（注：比值越高，分类能力越强；准确率越高，特征信息保留越好）")