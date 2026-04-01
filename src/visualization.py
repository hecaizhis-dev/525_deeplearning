import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay,classification_report
import torch


#画figure 1 2 专用。
def visualize_model_performance(record,fig_num=1):
    epochs=range(1,len(record['train_loss'])+1)
    plt.figure(figsize=(10,6))
    #画三线训练损失、训练准确率、测试准确率
    plt.plot(epochs,record['train_loss'],'r-o',label='Training Loss')
    plt.plot(epochs,record['train_acc'],'b-s',label='Training Accuracy')
    plt.plot(epochs,record['test_acc'],'g-^',label='Test Accuracy')
    plt.title('Model Performance')
    plt.xlabel('Epochs')
    plt.ylabel('Value')
    plt.legend(loc='lower left')#固定图例在左下角防止乱飞
    plt.grid(True)
    #存图
    file_path=f'output/graphs/model performance_{fig_num}.png'
    plt.savefig(file_path)
    plt.close()

#画figure 3 4 5 6专用。metric分别用train_loss(谁收敛最快）和test_acc（谁最终表现最好）+train_acc跑一次
def visualize_lr_sensitivity(record,metric='train_loss',fig_num=1):
    plt.figure(figsize=(10,6))
    
    #统一将指标转为列表处理，可以传入['train_acc','test_acc']
    metric_list=[metric] if isinstance(metric,str) else metric
    #train_acc和test_acc是同一个颜色，但是train_acc用实线，test_acc用虚线，而不是八个不同的颜色混在一起。
    colors=plt.cm.tab10.colors
    for idx,(label,rec) in enumerate(record.items()):
        color=colors[idx%len(colors)]
        epochs=range(1,len(rec[metric_list[0]])+1)
        for m in metric_list:
            linestyle='--' if m=='test_acc' else '-'
            display_label=f"{label} ({m})" if len(metric_list)>1 else label
            plt.plot(epochs,rec[m],color=color,linestyle=linestyle,label=display_label)

    #动态生成标题        
    exp_type="Learning Rate" if fig_num in [3,4] else "Batch Size"
    m_name="Loss" if 'loss' in str(metric) else "Accuracy"
    title=f"Impact of {exp_type} on {m_name}" 

    plt.title(title)
    plt.xlabel('Epochs')
    plt.ylabel("Value")
    plt.legend(loc='lower left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'output/graphs/comparison_{fig_num}.png')
    plt.close()


#结果对比 按照老师要求，这里使用csv导出
def visualize_compare_results(model,test_loader,results_num=100):#results_num代表对比多少个测试结果
    device=torch.device('cuda')
    model.eval()
    results=[]
    label={0:'negative',1:'neutral',2:'positive'}#标签从数字转换回文字
    with torch.no_grad():#在测试集上关掉梯度防止显存爆炸
        for batch in test_loader:
            if len(results)<results_num:#只保存results_num条结果
                input_ids=batch['input_ids'].to(device)
                attention_mask=batch['attention_mask'].to(device)
                labels=batch['labels'].to(device)
                text=batch['text']
                outputs=model(input_ids,attention_mask=attention_mask)
                preds=outputs.logits.argmax(dim=1)
                for i in range(len(preds)):
                    if len(results)<results_num:
                        results.append({
                            'News Headline':text[i],
                            'Actual Label':label[labels[i].item()],
                            'Predicted Label':label[preds[i].item()],
                            'Correct Label Nums':labels[i].item()==preds[i].item()
                        })
    #把所有结果转换为df并保存为csv
    df=pd.DataFrame(results)
    file_path=f'output/csv/compare_results.csv'
    df.to_csv(file_path,index=False,encoding='utf_8_sig')
    return df            



#老师没要求，但是我觉得有必要加上 基准模型的混淆矩阵+F1等指标
def visualize_confusion_and_f1(model,test_loader):
    device=torch.device('cuda')
    model.eval()
    y_true=[]
    y_pred=[]
    label={0:'negative',1:'neutral',2:'positive'}
    with torch.no_grad():
        for batch in test_loader:
            input_ids=batch['input_ids'].to(device)
            attention_mask=batch['attention_mask'].to(device)
            labels=batch['labels'].to(device)
            outputs=model(input_ids,attention_mask=attention_mask)
            preds=outputs.logits.argmax(dim=1)
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())

    #混淆矩阵
    cm=confusion_matrix(y_true,y_pred,labels=[0,1,2])
    cm_fig=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=[label[0],label[1],label[2]])
    plt.figure(figsize=(7,6))
    cm_fig.plot(cmap='Blues',values_format='d')
    plt.title('Confusion Matrix (Baseline)')
    plt.tight_layout()
    plt.savefig(f'output/graphs/model1_confusion_matrix.png')
    plt.close()

    #F1/precision/recall table
    report=classification_report(y_true,y_pred,target_names=[label[0],label[1],label[2]],output_dict=True,zero_division=0)
    df=pd.DataFrame(report).T
    df.to_csv('output/csv/model1_classification_report.csv',index=True,encoding='utf_8_sig')
    return df

    
    