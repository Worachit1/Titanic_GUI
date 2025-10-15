import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

# โหลดข้อมูล
train = pd.read_csv('D:/KKU LEARN/Year4_1/introDS/titanic/train.csv')

# เตรียมข้อมูล
# แปลง Sex เป็นตัวเลข
train['Sex'] = train['Sex'].map({'male': 0, 'female': 1})

# Cabin: ใช้แค่ตัวอักษรแรก (ถ้ามี) แทนเป็นตัวเลข, ถ้าไม่มีให้เป็น 0
train['Cabin'] = train['Cabin'].fillna('U')
train['Cabin'] = train['Cabin'].apply(lambda x: str(x)[0])
cabin_map = {c: i+1 for i, c in enumerate(sorted(train['Cabin'].unique()))}
train['Cabin'] = train['Cabin'].map(cabin_map)

# เติม missing values ใน Fare ด้วยค่ามัธยฐาน
train['Fare'] = train['Fare'].fillna(train['Fare'].median())

# เติม missing values ใน SibSp, Parch ด้วย 0 (ถ้ามี)
train['SibSp'] = train['SibSp'].fillna(0)
train['Parch'] = train['Parch'].fillna(0)


# เตรียม Embarked (แปลงเป็นตัวเลข)
embarked_map = {v: i for i, v in enumerate(train['Embarked'].dropna().unique())}
train['Embarked'] = train['Embarked'].map(embarked_map)
train['Embarked'] = train['Embarked'].fillna(0)

# เติม missing values ใน Age
train['Age'] = train['Age'].fillna(train['Age'].median())

# เลือกฟีเจอร์ใหม่
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
X = train[features]
y = train['Survived']

# แบ่ง train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.085, random_state=42)




# Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)
print(f'Naive Bayes Accuracy: {nb_acc:.4f}')

# --- Save model and cabin_map for GUI ---

# ลบไฟล์ joblib เก่า (ถ้ามี)
import os, joblib
for f in ['titanic_nb_model.joblib', 'titanic_cabin_map.joblib']:
	if os.path.exists(f):
		os.remove(f)

# บันทึกโมเดลใหม่
joblib.dump(nb, 'titanic_nb_model.joblib')
