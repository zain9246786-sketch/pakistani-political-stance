import os, sys, json, re, numpy as np, pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

d=pd.read_csv(sys.argv[1]) if sys.argv[1].endswith('.csv') else pd.read_excel(sys.argv[1]); out=sys.argv[2]
def maj(r):
    v,c=np.unique(r,return_counts=True); return int(v[c.argmax()]) if c.max()>=2 else 0
clean=lambda s: re.sub(r'\s+',' ',re.sub(r'[^\w\s]',' ',str(s).lower())).strip()
X=np.array([clean(t) for t in d.full_text])

def build(name):
    m=models.Sequential([layers.Input((100,)),layers.Embedding(5000,128)])
    if name=='CNN': m.add(layers.Conv1D(128,5,activation='relu')); m.add(layers.GlobalMaxPooling1D()); m.add(layers.Dense(64,activation='relu'))
    if name=='RNN': m.add(layers.SimpleRNN(128)); m.add(layers.Dense(128,activation='relu'))
    if name=='LSTM': m.add(layers.LSTM(128))
    if name=='GRU': m.add(layers.GRU(128)); m.add(layers.Dense(128,activation='relu'))
    m.add(layers.Dropout(0.5)); m.add(layers.Dense(3,activation='softmax'))
    m.compile('adam','sparse_categorical_crossentropy'); return m

res=[]
for p in ['PMLN','PPP','PTI']:
    y=np.array([maj(r) for r in d[[p+'a1',p+'a2',p+'a3']].values])
    for seed in range(5):
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=seed,stratify=y)
        preds={'Majority class':np.zeros_like(yte)}
        for nm,clf in [('SVM (linear)',SVC(kernel='linear')),('SVM (linear, class-weighted)',SVC(kernel='linear',class_weight='balanced')),('Logistic Regression (class-weighted)',LogisticRegression(max_iter=3000,class_weight='balanced'))]:
            preds[nm]=make_pipeline(TfidfVectorizer(max_features=5000,stop_words='english'),clf).fit(Xtr,ytr).predict(Xte)
        tok=Tokenizer(num_words=5000,oov_token='<oov>'); tok.fit_on_texts(Xtr)
        S=lambda a: pad_sequences(tok.texts_to_sequences(a),maxlen=100)
        for nm in ['CNN','RNN','LSTM','GRU']:
            tf.keras.utils.set_random_seed(seed)
            m=build(nm); m.fit(S(Xtr),ytr,epochs=5,batch_size=16 if nm=='GRU' else 64,verbose=0)
            preds[nm]=m.predict(S(Xte),verbose=0).argmax(1)
        for nm,pr in preds.items():
            P,R,F,_=precision_recall_fscore_support(yte,pr,average='macro',zero_division=0)
            pc=f1_score(yte,pr,average=None,labels=[0,1,2],zero_division=0)
            res.append(dict(target=p,seed=seed,model=nm,acc=accuracy_score(yte,pr),P=P,R=R,F1=F,F1_neutral=pc[0],F1_favour=pc[1],F1_against=pc[2]))
        print(p,seed,'done',flush=True)
r=pd.DataFrame(res); r.to_csv(out,index=False)
g=r.groupby(['model','target'])[['acc','P','R','F1','F1_favour','F1_against']].agg(['mean','std']).round(3)
print(g.to_string())
