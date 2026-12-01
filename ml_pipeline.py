import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance

TARGET_CANDIDATES={"target","num","output","heartdisease","heart_disease","disease","diagnosis","condition","label","class"}

def make_sample_data(n=360, seed=42):
    """Synthetic demonstration dataset only. It is not clinical data."""
    rng=np.random.default_rng(seed)
    age=rng.integers(29,78,n)
    sex=rng.integers(0,2,n)
    cp=rng.integers(0,4,n)
    trestbps=np.clip(rng.normal(130,18,n),90,200).round()
    chol=np.clip(rng.normal(245,45,n),120,420).round()
    fbs=rng.integers(0,2,n)
    restecg=rng.integers(0,3,n)
    thalach=np.clip(rng.normal(150-0.65*(age-45),20,n),75,205).round()
    exang=rng.integers(0,2,n)
    oldpeak=np.clip(rng.gamma(1.3,0.8,n),0,6).round(1)
    slope=rng.integers(0,3,n)
    ca=rng.integers(0,4,n)
    thal=rng.integers(0,3,n)
    score=-4.1+0.045*(age-45)+0.75*sex+0.55*(cp==0)+0.55*exang+0.28*(chol-230)/40+0.35*oldpeak+0.35*ca
    p=1/(1+np.exp(-score))
    target=rng.binomial(1,p)
    return pd.DataFrame({"age":age,"sex":sex,"cp":cp,"trestbps":trestbps,"chol":chol,"fbs":fbs,
        "restecg":restecg,"thalach":thalach,"exang":exang,"oldpeak":oldpeak,"slope":slope,
        "ca":ca,"thal":thal,"target":target})

def _binary_target(series):
    s=series.copy()
    if s.isna().any(): s=s.fillna(s.mode().iloc[0])
    numeric=pd.to_numeric(s,errors="coerce")
    if numeric.notna().all():
        vals=sorted(numeric.unique())
        if len(vals)<2: raise ValueError("Target column must contain at least two classes.")
        # UCI Cleveland commonly encodes 0 as absent and 1-4 as present.
        return (numeric>0).astype(int)
    normalized=s.astype(str).str.strip().str.lower()
    positive={"1","yes","true","present","positive","disease","heart disease","has disease"}
    negative={"0","no","false","absent","negative","no disease","normal"}
    mapped=normalized.map(lambda x: 1 if x in positive else (0 if x in negative else np.nan))
    if mapped.isna().any():
        enc=LabelEncoder().fit(normalized)
        if len(enc.classes_)!=2: raise ValueError("Target must be binary or convertible to a binary heart-disease label.")
        mapped=pd.Series(enc.transform(normalized),index=s.index)
    return mapped.astype(int)

def _make_preprocessor(X):
    numeric=list(X.select_dtypes(include=["number","bool"]).columns)
    categorical=[c for c in X.columns if c not in numeric]
    transformers=[]
    if numeric:
        transformers.append(("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),numeric))
    if categorical:
        try: encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
        except TypeError: encoder=OneHotEncoder(handle_unknown="ignore",sparse=False)
        transformers.append(("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",encoder)]),categorical))
    return ColumnTransformer(transformers,remainder="drop"),numeric,categorical

def _specificity(y_true, y_pred):
    """True-negative rate: TN / (TN + FP)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) else float("nan")


def _score_model(model,X):
    if hasattr(model,"predict_proba"):
        p=model.predict_proba(X)[:,1]
    elif hasattr(model,"decision_function"):
        raw=model.decision_function(X); p=(raw-raw.min())/(raw.max()-raw.min()+1e-9)
    else: p=model.predict(X).astype(float)
    return np.asarray(p)

def train_all_models(df,target_col,test_size=0.2,tune=False):
    if target_col not in df.columns: raise ValueError("Selected target column is missing.")
    data=df.copy().drop_duplicates()
    y=_binary_target(data[target_col])
    X=data.drop(columns=[target_col])
    # Remove columns that are entirely empty or constant.
    X=X.dropna(axis=1,how="all")
    X=X.loc[:,X.nunique(dropna=True)>1]
    if X.shape[1]==0: raise ValueError("No usable feature columns remain after cleaning.")
    if y.nunique()!=2: raise ValueError("The selected target must contain both classes.")
    if y.value_counts().min()<2: raise ValueError("Each target class needs at least two rows for a stratified split.")
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=42,stratify=y)
    preprocessor,num_cols,cat_cols=_make_preprocessor(X_train)
    models={
        "Logistic Regression":LogisticRegression(max_iter=1500,class_weight="balanced"),
        "K-Nearest Neighbors":KNeighborsClassifier(n_neighbors=min(5,max(1,len(X_train)//5))),
        "Decision Tree":DecisionTreeClassifier(random_state=42,class_weight="balanced"),
        "Random Forest":RandomForestClassifier(n_estimators=250,random_state=42,class_weight="balanced"),
        "Support Vector Machine":SVC(probability=True,class_weight="balanced",random_state=42),
        "Naive Bayes":GaussianNB(),
        "Gradient Boosting":GradientBoostingClassifier(random_state=42),
        "Extra Trees":ExtraTreesClassifier(n_estimators=250,random_state=42,class_weight="balanced")
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"]=XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.05,subsample=.9,
            colsample_bytree=.9,eval_metric="logloss",random_state=42,n_jobs=2)
    except Exception: pass
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"]=LGBMClassifier(n_estimators=180,verbosity=-1,random_state=42)
    except Exception: pass
    fitted={}; metric_rows=[]; roc={}; confusion_matrices={}
    for name,estimator in models.items():
        try:
            pipe=Pipeline([("preprocess",preprocessor),("model",estimator)])
            if tune and name=="Random Forest":
                params={"model__n_estimators":[150,250],"model__max_depth":[None,6,10]}
                cv=StratifiedKFold(n_splits=min(5,int(y_train.value_counts().min())),shuffle=True,random_state=42)
                pipe=GridSearchCV(pipe,params,cv=cv,scoring="f1",n_jobs=-1)
            pipe.fit(X_train,y_train)
            fitted[name]=pipe
            pred=pipe.predict(X_test); prob=_score_model(pipe,X_test)
            confusion_matrices[name]=confusion_matrix(y_test,pred,labels=[0,1]).tolist()
            try: auc=roc_auc_score(y_test,prob); fpr,tpr,_=roc_curve(y_test,prob); roc[name]=(fpr,tpr)
            except Exception: auc=np.nan; roc[name]=None
            metric_rows.append({"Model":name,"Accuracy":accuracy_score(y_test,pred),
                "Precision":precision_score(y_test,pred,zero_division=0),
                "Recall":recall_score(y_test,pred,zero_division=0),
                "F1-score":f1_score(y_test,pred,zero_division=0),
                "Specificity":_specificity(y_test,pred),"ROC-AUC":auc})
        except Exception as e:
            print(f"Skipping {name}: {e}")
    # 1D CNN over the transformed tabular feature vector.
    cnn_error=None
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(42)
        prep=preprocessor
        Xt_train=prep.fit_transform(X_train); Xt_test=prep.transform(X_test)
        Xt_train=np.asarray(Xt_train,dtype="float32"); Xt_test=np.asarray(Xt_test,dtype="float32")
        cnn=tf.keras.Sequential([
            tf.keras.layers.Input(shape=(Xt_train.shape[1],1)),
            tf.keras.layers.Conv1D(32,3,padding="same",activation="relu"),
            tf.keras.layers.MaxPooling1D(2),
            tf.keras.layers.Conv1D(64,3,padding="same",activation="relu"),
            tf.keras.layers.GlobalMaxPooling1D(),
            tf.keras.layers.Dense(32,activation="relu"),
            tf.keras.layers.Dropout(.25),
            tf.keras.layers.Dense(1,activation="sigmoid")
        ])
        cnn.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
        early=tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=8,restore_best_weights=True)
        cnn.fit(Xt_train.reshape(-1,Xt_train.shape[1],1),y_train,validation_split=.2,epochs=60,batch_size=16,callbacks=[early],verbose=0)
        cp=cnn.predict(Xt_test.reshape(-1,Xt_test.shape[1],1),verbose=0).ravel()
        yp=(cp>=.5).astype(int)
        confusion_matrices["1D CNN"]=confusion_matrix(y_test,yp,labels=[0,1]).tolist()
        fitted["1D CNN"]= {"model":cnn,"preprocessor":prep,"kind":"cnn","feature_columns":list(X.columns)}
        auc=roc_auc_score(y_test,cp); fpr,tpr,_=roc_curve(y_test,cp); roc["1D CNN"]=(fpr,tpr)
        metric_rows.append({"Model":"1D CNN","Accuracy":accuracy_score(y_test,yp),
            "Precision":precision_score(y_test,yp,zero_division=0),"Recall":recall_score(y_test,yp,zero_division=0),
            "F1-score":f1_score(y_test,yp,zero_division=0),"Specificity":_specificity(y_test,yp),"ROC-AUC":auc})
    except Exception as e:
        cnn_error=str(e)
    if not fitted: raise RuntimeError("No machine learning model trained successfully.")
    # Use best sklearn model for permutation importance; CNN remains separately evaluated.
    metrics=pd.DataFrame(metric_rows)
    best_name=metrics.sort_values("F1-score",ascending=False).iloc[0]["Model"]
    best=fitted[best_name]
    importance=None
    if isinstance(best,Pipeline):
        try:
            pi=permutation_importance(best,X_test,y_test,n_repeats=5,random_state=42,scoring="f1",n_jobs=-1)
            importance=pd.DataFrame({"Feature":X.columns,"Importance":pi.importances_mean}).sort_values("Importance",ascending=False)
        except Exception: pass
    schema={}
    for col in X.columns:
        s=X[col]
        if pd.api.types.is_numeric_dtype(s):
            med=pd.to_numeric(s,errors="coerce").median()
            schema[col]={"kind":"numeric","default":float(med) if pd.notna(med) else 0.0}
        else:
            opts=sorted(s.dropna().astype(str).unique().tolist())
            schema[col]={"kind":"categorical","options":opts or ["Unknown"],"default":(opts or ["Unknown"])[0]}
    return {"models":fitted,"metrics":metrics.to_dict("records"),"roc":roc,"feature_columns":list(X.columns),
            "input_schema":schema,"feature_importance":importance,"confusion_matrices":confusion_matrices,"cnn_error":cnn_error,
            "target_name":target_col,"class_counts":y.value_counts().to_dict()}

def predict_one(results,model_name,values):
    model=results["models"][model_name]
    row=pd.DataFrame([{c:values.get(c,np.nan) for c in results["feature_columns"]}])
    if isinstance(model,dict) and model.get("kind")=="cnn":
        x=model["preprocessor"].transform(row)
        prob=float(model["model"].predict(np.asarray(x,dtype="float32").reshape(1,-1,1),verbose=0).ravel()[0])
        return int(prob>=.5),prob
    pred=int(model.predict(row)[0])
    prob=float(_score_model(model,row)[0])
    return pred,prob
