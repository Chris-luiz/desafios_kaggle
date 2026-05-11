import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pandas import DataFrame
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

def ver_correlacao(alvo_corr, show_print=False):
    if (show_print):
        print(alvo_corr)
    
    plt.figure(figsize=(4, 8)) 
    sns.heatmap(alvo_corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Mapa de correlação")
    plt.show()
    
   
def limpar(df: DataFrame):
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Cabin'] = df['Cabin'].str[0].fillna('U')
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = np.where(df['FamilySize'] == 1, 1, 0)
    df.drop(columns=['PassengerId', 'Ticket', 'Name'], inplace=True)
    
    df = pd.get_dummies(df, columns=['Sex', 'Cabin', 'Title', 'Embarked'])
    return df

def main():
    df_train = pd.read_csv("train.csv")
    df_test = pd.read_csv("test.csv")

    passenger_ids = df_test['PassengerId']
    
    df_train = limpar(df_train)
    df_test = limpar(df_test)
    
    # correlacao = df_train.corr()
    # target_corr = correlacao[['Survived']].sort_values(by='Survived', ascending=False)
    # ver_correlacao(target_corr, True),
    
    X = df_train.drop(columns=['Survived'])
    y = df_train['Survived']
    
    X, X_real_test = X.align(df_test, join='left', axis=1, fill_value=0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_real_test_scaled = scaler.transform(X_real_test)
    
    
    # PREDIÇÃO DE TESTE
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42) 
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    
    

    # MATRIZ DE CONFUSÃO DO TESTE
    resultados = pd.DataFrame({'Real': y_test, 'Previsto': y_pred})
    print(resultados.head(10))
    
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8,6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Morreu', 'Viveu'])
    disp.plot(cmap='Blues', values_format='d')
    plt.title(f"Erros e Acertos (Acurácia: {model.score(X_test, y_test):.2f})")
    plt.show()
    
    print(classification_report(y_test, y_pred, target_names=['Morreu', 'Viveu']))

    # PREDIÇÃO REAL
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42) 
    model.fit(X_scaled, y)

    y_pred = model.predict(X_real_test_scaled)

    submissao = pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': y_pred
    })

    submissao.to_csv('submission.csv', index=False)
    print("Arquivo 'submission.csv' criado com sucesso! Boa sorte no Kaggle!")
   
main()


# Nome          Original,           Tradução,O que representa?
# PassengerId,  ID do Passageiro,   Um número único de identificação para cada pessoa.
# Pclass,       Classe do Bilhete,  "1ª, 2ª ou 3ª classe (um indicador socioeconômico)."
# Name,         Nome,               Nome completo do passageiro.
# Sex,          Sexo,               Masculino (male) ou Feminino (female).
# Age,          Idade,              Idade em anos.
# SibSp,        Irmãos/Cônjuges,    Quantos irmãos ou cônjuges o passageiro tinha a bordo.
# Parch,        Pais/Filhos,        Quantos pais ou filhos o passageiro tinha a bordo.
# Ticket,       Bilhete,            O número do ticket/passagem.
# Fare,         Tarifa,             O preço pago pela passagem.
# Cabin,        Cabine,             O número da cabine onde ficava o passageiro.
# Embarked,     Porto de Embarque,  "Onde o passageiro subiu (C = Cherbourg, Q = Queenstown, S = Southampton)."