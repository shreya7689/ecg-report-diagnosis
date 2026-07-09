import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,auc
import numpy as np

def plot_training(losses,accs):
    plt.plot(losses,label="Loss")
    plt.plot(accs,label="Val Acc")
    plt.legend(); plt.title("Training"); plt.show()

def plot_roc(y_true,probs,num_classes):
    y_true=y_true.cpu().numpy()
    probs=probs.cpu().numpy()

    for i in range(num_classes):
        fpr,tpr,_=roc_curve((y_true==i).astype(int),probs[:,i])
        plt.plot(fpr,tpr,label=f"Class {i} AUC={auc(fpr,tpr):.2f}")

    plt.plot([0,1],[0,1],'k--')
    plt.legend(); plt.title("ROC"); plt.show()