from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import numpy as np

data = ['アメリカ', 'イギリス', '日本']
encoder = LabelEncoder()
label = encoder.fit_transform(data)
print(label)

data = np.array(data)
encoder = OneHotEncoder(sparse_output=False)
label = encoder.fit_transform(data.reshape(-1, 1))
print(label)
