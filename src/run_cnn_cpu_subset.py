import json, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES=True
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
ROOT=Path('/mnt/data/plant_project_work'); DATA=ROOT/'data/raw/PlantVillage'; OUT=ROOT/'results'; FIG=OUT/'figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
IMG_SIZE=48; MAX_PER_CLASS=70; EPOCHS=2; BATCH=128; exts={'.jpg','.jpeg','.png'}
classes=[]; files=[]; labels=[]; full_counts={}
for d in sorted([p for p in DATA.iterdir() if p.is_dir() and not p.name.startswith('__')]):
    imgs=[p for p in d.rglob('*') if p.suffix.lower() in exts and not p.name.startswith('._')]
    if not imgs: continue
    full_counts[d.name]=len(imgs); classes.append(d.name); random.shuffle(imgs)
    idx=len(classes)-1
    for p in imgs[:MAX_PER_CLASS]: files.append(p); labels.append(idx)

def prep(path):
    img=Image.open(path).convert('RGB').resize((IMG_SIZE,IMG_SIZE))
    arr=np.asarray(img).astype('float32')/255.0
    mean=np.array([0.485,0.456,0.406],dtype='float32'); std=np.array([0.229,0.224,0.225],dtype='float32')
    return np.transpose((arr-mean)/std,(2,0,1))
print('preload', len(files), 'images', flush=True)
X=np.stack([prep(p) for p in files]).astype('float32'); y=np.array(labels,dtype='int64')
tr_i,tmp_i,tr_y,tmp_y=train_test_split(np.arange(len(y)), y, test_size=.3, stratify=y, random_state=SEED)
va_i,te_i,va_y,te_y=train_test_split(tmp_i, tmp_y, test_size=.5, stratify=tmp_y, random_state=SEED)
class ArrDS(Dataset):
    def __init__(self,idx): self.idx=idx
    def __len__(self): return len(self.idx)
    def __getitem__(self,i): return torch.from_numpy(X[self.idx[i]]), torch.tensor(y[self.idx[i]])
train=DataLoader(ArrDS(tr_i),batch_size=BATCH,shuffle=True); val=DataLoader(ArrDS(va_i),batch_size=BATCH); test=DataLoader(ArrDS(te_i),batch_size=BATCH)
class TinyCNN(nn.Module):
 def __init__(self,n): super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,n))
 def forward(self,x): return self.net(x)
class SmallCNN(nn.Module):
 def __init__(self,n): super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(128,n))
 def forward(self,x): return self.net(x)
class ResBlock(nn.Module):
 def __init__(self,c): super().__init__(); self.b=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.BatchNorm2d(c),nn.ReLU(),nn.Conv2d(c,c,3,padding=1),nn.BatchNorm2d(c)); self.r=nn.ReLU()
 def forward(self,x): return self.r(x+self.b(x))
class ResidualCNN(nn.Module):
 def __init__(self,n): super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),ResBlock(32),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),ResBlock(64),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(64,n))
 def forward(self,x): return self.net(x)
class DWBlock(nn.Module):
 def __init__(self,cin,cout): super().__init__(); self.b=nn.Sequential(nn.Conv2d(cin,cin,3,padding=1,groups=cin),nn.BatchNorm2d(cin),nn.ReLU(),nn.Conv2d(cin,cout,1),nn.BatchNorm2d(cout),nn.ReLU())
 def forward(self,x): return self.b(x)
class DepthwiseCNN(nn.Module):
 def __init__(self,n): super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),DWBlock(24,48),nn.MaxPool2d(2),DWBlock(48,96),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(96,n))
 def forward(self,x): return self.net(x)
class SECNN(nn.Module):
 def __init__(self,n): super().__init__(); self.f=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,96,3,padding=1),nn.BatchNorm2d(96),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten()); self.h=nn.Linear(96,n)
 def forward(self,x): return self.h(self.f(x))
models={'TinyCNN':TinyCNN,'SmallCNN':SmallCNN,'ResidualCNN':ResidualCNN,'DepthwiseCNN':DepthwiseCNN,'SE-CNN':SECNN}
def eval_model(m,loader):
 m.eval(); true=[]; pred=[]; total=0; loss_sum=0; crit=nn.CrossEntropyLoss()
 with torch.no_grad():
  for xb,yb in loader:
   out=m(xb); loss=crit(out,yb); loss_sum+=loss.item()*len(yb); total+=len(yb); pred+=out.argmax(1).numpy().tolist(); true+=yb.numpy().tolist()
 pr,re,f1,_=precision_recall_fscore_support(true,pred,average='macro',zero_division=0)
 return {'loss':loss_sum/total,'accuracy':accuracy_score(true,pred),'precision_macro':pr,'recall_macro':re,'f1_macro':f1}, np.array(true), np.array(pred)
results=[]; hist={}; best=(-1,None,None,None)
for name,Cls in models.items():
 print('TRAIN', name, flush=True); m=Cls(len(classes)); opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=1e-4); crit=nn.CrossEntropyLoss(); h=[]
 for ep in range(1,EPOCHS+1):
  m.train(); loss_sum=0
  for xb,yb in train:
   opt.zero_grad(); out=m(xb); loss=crit(out,yb); loss.backward(); opt.step(); loss_sum+=loss.item()*len(yb)
  vm,_,_=eval_model(m,val); row={'epoch':ep,'train_loss':loss_sum/len(train.dataset),**{f'val_{k}':float(v) for k,v in vm.items()}}; h.append(row); print(name,row,flush=True)
 tm,t,p=eval_model(m,test); results.append({'model':name,**{k:float(v) for k,v in tm.items()}}); hist[name]=h; torch.save(m.state_dict(),OUT/f'{name}_best.pt')
 if tm['f1_macro']>best[0]: best=(tm['f1_macro'],name,t,p)
summary={'mode':'CPU fast reproducible subset','seed':SEED,'image_size':IMG_SIZE,'max_per_class':MAX_PER_CLASS,'epochs':EPOCHS,'batch_size':BATCH,'classes':classes,'class_counts_full':full_counts,'split_sizes':{'train':len(tr_i),'val':len(va_i),'test':len(te_i)},'results':results,'histories':hist,'best_model':best[1]}
(OUT/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
plt.figure(figsize=(9,5))
for n,h in hist.items(): plt.plot([r['epoch'] for r in h],[r['train_loss'] for r in h],label=n)
plt.xlabel('Epoch'); plt.ylabel('Train loss'); plt.title('Loss по эпохам'); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG/'loss_curves.png',dpi=160); plt.close()
plt.figure(figsize=(9,5))
for n,h in hist.items(): plt.plot([r['epoch'] for r in h],[r['val_f1_macro'] for r in h],label=n)
plt.xlabel('Epoch'); plt.ylabel('Validation macro F1'); plt.title('Macro F1 на validation'); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG/'f1_curves.png',dpi=160); plt.close()
plt.figure(figsize=(8,4.5)); plt.bar([r['model'] for r in results],[r['f1_macro'] for r in results]); plt.xticks(rotation=25,ha='right'); plt.ylabel('Macro F1'); plt.title('Сравнение моделей'); plt.tight_layout(); plt.savefig(FIG/'model_comparison_f1.png',dpi=160); plt.close()
cm=confusion_matrix(best[2],best[3],labels=list(range(len(classes))))
plt.figure(figsize=(10,8)); plt.imshow(cm); plt.colorbar(); plt.xticks(range(len(classes)),classes,rotation=90,fontsize=6); plt.yticks(range(len(classes)),classes,fontsize=6); plt.title('Confusion matrix: '+best[1]); plt.tight_layout(); plt.savefig(FIG/'confusion_matrix_best.png',dpi=180); plt.close()
plt.figure(figsize=(10,5)); plt.bar(full_counts.keys(), full_counts.values()); plt.xticks(rotation=90,fontsize=6); plt.ylabel('Images'); plt.title('Распределение классов в полном датасете'); plt.tight_layout(); plt.savefig(FIG/'class_distribution.png',dpi=160); plt.close()
print('DONE', json.dumps(results,ensure_ascii=False,indent=2), flush=True)
