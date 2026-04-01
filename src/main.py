from training import *
from data_preprocessing import *
from visualization import *

if __name__=='__main__':

    #实验逻辑说明
    #Figure 1(基准实验)使用 CrossEntropyLoss学习率 2e-5Batch Size 16。 
    #Figure 2(损失函数对比)保持其他不变只换 Loss。 
    #Figure 3&4(学习率敏感性)在figure 1条件下测试 [0.001,0.0001,0.00001,0.00002]。 
    #Figure 5&6(批次大小影响)在figure 1条件下测试 [8,16,32,64,128]。


    #figure 1
    #训练和评估
    train_ds,test_ds=split_dataset(0.2)
    train_loader,test_loader=create_loader(train_ds,test_ds,16) #最后一个数字是batch_size
    model_1,opt,crit=define_training(2e-5,'CrossEntropyLoss')
    record=training(model_1,opt,crit,train_loader,test_loader,10) #最后一个数是epochs FinBERT跑10-15轮足够这里我们跑10轮。
    #画图
    visualize_model_performance(record) #这里会直接保存图片到output/graphs里。
    #基准模型的混淆矩阵+F1等指标
    visualize_confusion_and_f1(model_1,test_loader)


    #Figure 2 换一个loss
    model_2,opt_2,crit_2= define_training(2e-5,'MultiMarginLoss')
    record_2=training(model_2,opt_2,crit_2,train_loader,test_loader,10)
    visualize_model_performance(record_2,fig_num=2)

    #Figure 3 & 4 跑4种学习率的train_loss和test_acc+train_acc图
    lr_results={} 
    for l in [0.001,0.0001,0.00001,0.00002]:
        m,o,c=define_training(l,'CrossEntropyLoss')
        lr_results[f'LR={l:.0e}']=training(m,o,c,train_loader,test_loader,10)#统一显示指标，不让0.001和1e-05这种混在一起
        del m  #删除模型引用
        torch.cuda.empty_cache() #清理显存
    
    visualize_lr_sensitivity(lr_results,metric='train_loss',fig_num=3)
    visualize_lr_sensitivity(lr_results,metric=['train_acc','test_acc'],fig_num=4)

    # Figure 5 & 6 跑5种Batch Size的train_loss和test_acc+train_acc图
    bs_results={}
    for b in [8,16,32,64,128]:
        t_ld,v_ld=create_loader(train_ds,test_ds,b) 
        m,o,c=define_training(2e-5,'CrossEntropyLoss')
        bs_results[f'BS={b}']=training(m,o,c,t_ld,v_ld,10)
        del m  #删除模型引用
        torch.cuda.empty_cache() #清理显存

    visualize_lr_sensitivity(bs_results,metric='train_loss',fig_num=5)
    visualize_lr_sensitivity(bs_results,metric=['train_acc','test_acc'],fig_num=6) 


    #结果对比存为csv放在output/csv里
    df_res=visualize_compare_results(model_1,test_loader,100)




