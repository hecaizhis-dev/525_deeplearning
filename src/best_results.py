from training import *
from data_preprocessing import *
from visualization import *

if __name__=='__main__':

    #直接用main.py得到的最好的参数跑一遍并画图
    train_ds,test_ds=split_dataset(0.2)
    train_loader,test_loader=create_loader(train_ds,test_ds,32) 
    model_1,opt,crit=define_training(1e-5,'CrossEntropyLoss')
    record=training(model_1,opt,crit,train_loader,test_loader,10) 
    #画图
    visualize_model_performance(record) 
    #基准模型的混淆矩阵+F1等指标
    visualize_confusion_and_f1(model_1,test_loader)






