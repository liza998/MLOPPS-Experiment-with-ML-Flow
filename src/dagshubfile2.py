print("1")
import mlflow 
print("2")
import mlflow.sklearn
print("3")
import numpy as np
print("4")  
import pandas as pd 
print("5")
import seaborn as sns
print("6")
import matplotlib.pyplot as plt
print("7")
from sklearn.model_selection import train_test_split 
print("8")
from sklearn.ensemble import RandomForestClassifier
print("9")
from sklearn.metrics import accuracy_score,confusion_matrix 
print("10")
import dagshub 

dagshub.init(repo_owner='lizarizwana65', repo_name='MLOPPS-Experiment-with-ML-Flow', mlflow=True)

print("Setting Experiment")
mlflow.set_experiment("My_first_MLFLOW_experiment")

print("2. Tracking URI set")
mlflow.set_tracking_uri("https://dagshub.com/lizarizwana65/MLOPPS-Experiment-with-ML-Flow.mlflow")


data = pd.read_csv(r"C:\Users\Levovo_\Pictures\MLOPPS-Experiment-with-ML-Flow\Data\diabetes.csv")
print("Load Dataset completed")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]
print("Dependent and Indepedent variables seperated") 

X_train, X_test,y_train,y_test = train_test_split(X,y, test_size=0.2,random_state=42) 
print("Divide the Dataset into Train_test_split") 


n_estimators = 200
max_depth = 8
min_samples_split= 200 
print("Parametrs are completed") 

with mlflow.start_run():
    rf = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth, min_samples_split=min_samples_split)
    print("Model is create")
    rf.fit(X_train,y_train)
    print("Dataset fit on model")
    y_pred = rf.predict(X_test)
    print("Get Prediction From Model")
    accuracy= accuracy_score(y_test,y_pred)
    print("accuracy score is complete") 
    

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_param("n_estimators",n_estimators)
    mlflow.log_param("max_depth",max_depth)
    mlflow.log_param("min_samples_split",min_samples_split)
    # log the model
    mlflow.sklearn.log_model(rf, "RandomForest")

    # creating a confusion Marixlog 

    cm = confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(10,12))
    sns.heatmap(cm, annot=True, cmap='Blues')
    plt.ylabel("Actual")
    plt.xlabel("Predict")
    plt.title("Confusion Matrix")
    print("confusion Matrix is created") 


    # save plot 
    plt.savefig("confusion-matrix.png")
    print("saved into pngformat") 

    mlflow.log_artifact("confusion-matrix.png")
    print("logged_artifact intomlflow") 
    mlflow.log_artifact(__file__)
    print("File is gotten") 
    

    print(f"Accuracy is : {accuracy*100}%")
    

