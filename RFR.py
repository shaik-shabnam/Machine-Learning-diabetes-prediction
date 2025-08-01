import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


df=pd.read_csv('diabetes.csv')
print(df.info())
print(df.head())

print(df['Outcome'].value_counts())

#checking for null values
print(df.isnull().sum())
print("no.of missing values in glucose:",df[df['Glucose']==0].shape[0])
print("no.of missing values in bp:",df[df['BloodPressure']==0].shape[0])

#replacing 0 with replace() method
df['Glucose']=df['Glucose'].replace(0,df['Glucose'].mean())
df['BloodPressure']=df['BloodPressure'].replace(0,df['BloodPressure'].mean())


#after using replace
print("no.of missing values in glucose:",df[df['Glucose']==0].shape[0])
print("no.of missing values in bp:",df[df['BloodPressure']==0].shape[0])


#data splitting
x=df.drop(columns='Outcome',axis=1)#used simple syntax for loading no.of features into x except outcome(so dropping only outcome from the dataset into x)
y=df['Outcome']
print(x.head())
print(y.head())

#applying standard scaler on dataset because we have different types of data like int,float
sc=StandardScaler()
sc.fit(x)
sc1=sc.transform(x)
print(sc1)

#training data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=50)

#algorithm
lr=RandomForestClassifier()
lr.fit(x_train,y_train)
lr_pred=lr.predict(x_test)
accuracy=accuracy_score(lr_pred,y_test)
print("accuracy is:",accuracy*100)



