import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report

df = pd.read_csv(r'C:\Users\Matheus\Downloads\ai4i2020.csv')
df = df.drop(['UDI', 'Product ID'], axis=1)

le = LabelEncoder()
df['Type'] = le.fit_transform(df['Type'])

# 0 = Sem Falha, 1 = TWF, 2 = HDF, 3 = PWF, 4 = OSF, 5 = RNF
df['Failure_Type'] = 0
df.loc[df['TWF'] == 1, 'Failure_Type'] = 1
df.loc[df['HDF'] == 1, 'Failure_Type'] = 2
df.loc[df['PWF'] == 1, 'Failure_Type'] = 3
df.loc[df['OSF'] == 1, 'Failure_Type'] = 4
df.loc[df['RNF'] == 1, 'Failure_Type'] = 5

#Treino e Teste
X = df.drop([ 'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'Failure_Type'], axis=1)
y = df['Failure_Type']
x_train, x_test, y_train, y_test = train_test_split(X,y)
modelo = DecisionTreeClassifier(class_weight='balanced', random_state=42)
modelo.fit(x_train, y_train)
previsoes = modelo.predict(x_test)

#Matriz de Confusao
nomes_falhas = ['Normal', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
cm = confusion_matrix(y_test, previsoes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=nomes_falhas)
disp.plot(cmap='Blues', xticks_rotation='vertical')
plt.show()
print(classification_report(y_test, previsoes, target_names=nomes_falhas))