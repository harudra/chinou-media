import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import MinMaxScaler, StandardScaler

housing = fetch_california_housing()
df_housing = pd.DataFrame(housing.data, columns=housing.feature_names)
df_housing['Price'] = housing.target
df_housing['Price'].hist(bins=50)

X = df_housing[df_housing['Price'] < 5]
X['Price'].hist(bins=50)

scaler1 = MinMaxScaler()
df_housing['Price_MinMax'] = scaler1.fit_transform(df_housing[['Price']])

scaler2 = MinMaxScaler()
X['Price_MinMax'] = scaler2.fit_transform(X[['Price']])

standard_scaler1 = StandardScaler()
df_housing['Price_Standard'] = standard_scaler1.fit_transform(df_housing[['Price']])

standard_scaler2 = StandardScaler()
X['Price_Standard'] = standard_scaler2.fit_transform(X[['Price']])

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

# 全データ
df_housing['Price'].hist(bins=50, ax=axes[0, 0])
axes[0, 0].set_title('All Data: Original')

df_housing['Price_MinMax'].hist(bins=50, ax=axes[0, 1])
axes[0, 1].set_title('All Data: Min-Max')

df_housing['Price_Standard'].hist(bins=50, ax=axes[0, 2])
axes[0, 2].set_title('All Data: Standardization')

# 50万ドル以上を削除したデータ
X['Price'].hist(bins=50, ax=axes[1, 0])
axes[1, 0].set_title('Filtered Data: Original')

X['Price_MinMax'].hist(bins=50, ax=axes[1, 1])
axes[1, 1].set_title('Filtered Data: Min-Max')

X['Price_Standard'].hist(bins=50, ax=axes[1, 2])
axes[1, 2].set_title('Filtered Data: Standardization')

# 軸ラベル
for ax in axes.flat:
    ax.set_ylabel('Frequency')

axes[0, 0].set_xlabel('Price (100,000 dollars)')
axes[1, 0].set_xlabel('Price (100,000 dollars)')

axes[0, 1].set_xlabel('Scaled Price (0-1)')
axes[1, 1].set_xlabel('Scaled Price (0-1)')

axes[0, 2].set_xlabel('Standardized Price (z-score)')
axes[1, 2].set_xlabel('Standardized Price (z-score)')

plt.tight_layout()
plt.show()
