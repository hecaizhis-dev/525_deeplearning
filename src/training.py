import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import os
import sys
from sklearn.model_selection import train_test_split
from data_preprocessing import pre_processing,f_dataset
from torch.optim import AdamW

#针对4080 Laptop优化训练加速，不同显卡的请注销下面几行
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True

#CrossEntropy类别权重:负/中/正 
_CE_WEIGHT=torch.tensor([2.67,0.56,1.18],dtype=torch.float32)

def split_dataset(test_size=0.2):
    ds,tokenizer=pre_processing()

    df=pd.read_csv('data/dataset/all-data.csv',names=['sentiment','text'],encoding='latin-1')

    #划分训练集和测试集 让情绪和文本同时被切分，不让其分开。
   #X=df['text']
    y=df['sentiment']
    #X_train,X_test,y_train,y_test=..
    train,test=train_test_split(
        df,
        test_size=test_size,
        random_state=78,
        shuffle=True,
        stratify=y
    )

   
    #创造dataset 注意这里label会自动转换为数字哦。
    train_ds=f_dataset(train['text'],train['sentiment'],tokenizer,64)
    test_ds=f_dataset(test['text'],test['sentiment'],tokenizer,64)
    
    return train_ds,test_ds

def create_loader(train_ds,test_ds,batch_size=8):
    #打乱训练集，不打乱测试集
    pin=torch.cuda.is_available()
    train_loader=DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=pin,
    )
    test_loader=DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=pin,
    )
    return train_loader,test_loader

def define_training(lr=2e-5,func_name='CrossEntropyLoss'):
    model_name="ProsusAI/finbert"
    model=AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3
    )
    device=torch.device('cuda')#直接用显卡跑哈
    model.to(device)
    #model=torch.compile(model)#编译加速训练 有bug弃用

    #定义优化器和损失函数
    opt=AdamW(model.parameters(),lr=lr)
    if func_name=='CrossEntropyLoss':#按照老师要求需要用不同损失函数进行对比
        crit=torch.nn.CrossEntropyLoss(weight=_CE_WEIGHT.to(device))
    elif func_name=='NLLLoss':#这个暂时没用上
        crit=torch.nn.NLLLoss()
    else:
        crit=torch.nn.MultiMarginLoss()
    return model,opt,crit

def training(model,opt,crit,train_loader,test_loader,epochs):

    #记录每一轮指标
    record={   
        'train_loss':[],
        'train_acc':[],
        'test_acc':[]
    }
    device=torch.device('cuda')
    nb=torch.cuda.is_available()
    for epo in range(epochs):
        #训练
        model.train()
        train_loss_all=0
        train_all=0
        correct_train=0
        #进度条
        loop=tqdm(train_loader)

        for batch in loop:
            #所有数据移动到显卡
            input_ids=batch['input_ids'].to(device,non_blocking=nb)
            attention_mask=batch['attention_mask'].to(device,non_blocking=nb)
            labels=batch['labels'].to(device,non_blocking=nb)
            opt.zero_grad()
            outputs=model(input_ids,attention_mask=attention_mask)
            logits=outputs.logits
            loss=crit(logits,labels)
            loss.backward()
            opt.step()
            #数据统计
            train_loss_all+=loss.item()
            train_all+=labels.size(0)
            pred=logits.argmax(dim=1)
            correct_train+=pred.eq(labels).sum().item()
            #进度条更新
            loop.set_postfix(loss=loss.item())
        #验证
        model.eval()
        test_all=0
        correct_test=0
        with torch.no_grad():#关掉梯度防止显存爆炸
            for batch in test_loader:
                #所有数据移动到显卡
                input_ids=batch['input_ids'].to(device,non_blocking=nb)
                attention_mask=batch['attention_mask'].to(device,non_blocking=nb)
                labels=batch['labels'].to(device,non_blocking=nb)

                outputs_t=model(input_ids,attention_mask=attention_mask) 
                pred_t=outputs_t.logits.argmax(dim=1)#注意这里要用outputs的logits
                #数据统计
                test_all+=labels.size(0)
                correct_test+=pred_t.eq(labels).sum().item()

            #计算每轮的指标
            train_loss=train_loss_all/len(train_loader)
            train_acc=correct_train/train_all
            test_acc=correct_test/test_all
            #保存指标
            record['train_loss'].append(train_loss)
            record['train_acc'].append(train_acc)
            record['test_acc'].append(test_acc)

    return record
            







    
