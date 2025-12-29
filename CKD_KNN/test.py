import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arff
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix

print('Libraries loaded successfully!')

file_path = 'Chronic_Kidney_Disease/chronic_kidney_disease_full.arff'


try:
     with open(file_path, 'r') as f:
        dataset = arff.load(f)
     data = dataset['data']
     attributes = [attr[0] for attr in dataset['attributes']]

     df = pd.DataFrame(data, columns=attributes)
   
     print("Dataset Loaded Successfully.")   
     print(f"Dimensions: {df.shape}")
except FileNotFoundError:
    print(f"Error: The file was not found at {file_path}. Please check the path.")
except Exception as e:
    print(f"An error occurred: {e}")                 



df.replace(['?','\t?'],np.nan, inplace=True)


numeric_cols= ['age','bp','bgr','bu','sc','sod','pot','hemo','pcv','wbcc','rbcc']
categorical_cols = ['sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane', 'class']

df.columns= df.columns.str.strip()

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors = 'coerce')


num_imputer = SimpleImputer(strategy= 'mean')
cat_imputer = SimpleImputer(strategy='most_frequent')

df[numeric_cols]= num_imputer.fit_transform(df[numeric_cols])
df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])


label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col]= le.fit_transform(df[col])
    label_encoders[col]=le

X= df.drop('class', axis =1)
Y= df['class']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, Y, test_size=0.2, random_state=42
)
print("Preprocessing Complete.")

#Dimensionality Reduction
print("\nApplying PCA :")

pca = PCA(n_components= 0.95)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print(f"Original feature count: {X_train.shape[1]}")
print(f"Reduced feature count: {X_train_pca.shape[1]}")
print(f"Explained Variance Ratio: {np.sum(pca.explained_variance_ratio_):.4f}")

print("\nTraining KNN on PCA Data :")
k_values = range(1, 21)
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)

    knn.fit(X_train_pca,Y_train)

    Y_pred = knn.predict(X_test_pca)

    acc = accuracy_score(Y_test,Y_pred)
    accuracies.append(acc)
    print(f"k= {k} : Accuracy = {acc:.4f}" )

print(f"k_values length: {len(k_values)}")
print(f"accuracies length: {len(accuracies)}")

plt.figure(figsize=(10,6))
plt.plot(k_values, accuracies, marker='o', linestyle='-', color='b')
plt.title('Effect of k on Classification Accuracy')
plt.xlabel('Value of k (Number of Neighbors)')
plt.ylabel('Accuracy Score')
plt.xticks(k_values)
plt.grid(True)
plt.show()

best_k= k_values[np.argmax(accuracies)]
print(f"\nBest k found: {best_k} with accuracy {max(accuracies): .4f}")

final_knn = KNeighborsClassifier(n_neighbors= best_k)
final_knn.fit(X_train_pca, Y_train)
final_pred = final_knn.predict(X_test_pca)

print("\nDetailed Classification Report for Best k:")
print(classification_report(Y_test, final_pred))


