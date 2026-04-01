import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer

#定义数据集类
class f_dataset(Dataset):
    def __init__(self,texts,labels,tokenizer,max_len):
        self.texts=texts
        self.labels=labels
        self.tokenizer=tokenizer
        self.max_length=max_len
        self.labels_numeric={
            'negative':0,
            'neutral':1,
            'positive':2

        }#把标签转换为数字

    #返回数据集总行数
    def __len__(self):
        return len(self.texts)        


    def __getitem__(self, index):
        #得到第index条文本和对应标签、标签转换后的数字。
        text=str(self.texts.iloc[index])
        label=str(self.labels.iloc[index])
        label_nemeric=int(self.labels_numeric[label])
        #文本转化为数字向量
        encoding=self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'#返回张 量Tensor而不是默认List
        )
        #降维encoding(tokenizer)
        item={
            'text':text,
            'input_ids':encoding['input_ids'].squeeze(),
            'attention_mask':encoding['attention_mask'].squeeze(),
            'labels':torch.tensor(label_nemeric,dtype=torch.long) 
        }

        return item


def pre_processing():
    #读取数据，注意加上表头。由于数据集里存在特殊符号，这里不用utf-8编码格式，使用latin-1
    df=pd.read_csv('data/dataset/all-data.csv',names=['sentiment','text'],encoding='latin-1')
    #初始化tokenizer，此处用金融专用FinBERT
    model="ProsusAI/finbert"
    tokenizer=AutoTokenizer.from_pretrained(model)
    #转换数据集每列为所需要的list格式
    texts=df['text'].tolist()
    labels=df['sentiment'].tolist()
    #构建dataset
    ds=f_dataset(texts,labels,tokenizer,64)
    return ds,tokenizer








