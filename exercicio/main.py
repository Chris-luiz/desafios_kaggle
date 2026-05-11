import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, 
    accuracy_score,
    roc_auc_score, 
    precision_recall_curve,
    classification_report, 
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)
from pandas import DataFrame

def transformar(df: DataFrame):
    df.drop(columns=["UDI", "Product ID", 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'], inplace=True)
    df = pd.get_dummies(df, columns=['Type'])
    
    return df

def main():
    df = pd.read_csv('dataset.csv')

    df = transformar(df)

    correlacao = df.corr()
    correlacao = correlacao[['Machine failure']].sort_values(by="Machine failure", ascending=False)

    sns.heatmap(
        correlacao,
        annot=True, 
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Correlação de variaveis")
    # plt.show()

    X = df.drop(columns=['Machine failure'])
    y = df['Machine failure']

    rfc_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    
    test_sizes = [0.1, 0.2, 0.3]
    
    for test_size in test_sizes:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
        # X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)
        
        voting = VotingClassifier(
            estimators=[
                ('rfc', rfc_model),
                ('gb', gb_model)
            ],
            voting="soft",
        )

        voting.fit(X_train, y_train)

        y_pred = voting.predict(X_test)

        # resultados = pd.DataFrame({'Real': y_test, 'Previsto': y_pred})
        # print(resultados)
        
        # confusion_matrix_result = confusion_matrix(y_test, y_pred)
        # precision, recall, thresholds = precision_recall_curve(y_test, y_pred)
        # roc_auc_result = roc_auc_score(y_test, y_pred)
        
        print(f"Acurácia: {accuracy_score(y_pred, y_test)}")
        print(f"Matriz de confusão: \n {confusion_matrix(y_test, y_pred)}")
        print(f"Classification Report: \n {classification_report(y_test, y_pred)}")
        print(f"Curva AUC: {roc_auc_score(y_test, y_pred)}")
        print('\n\n\n')

    # resultados.to_csv('pred.csv')
main()
