import torch, numpy as np, cv2, matplotlib.pyplot as plt

class GradCAM:
    def __init__(self,model,layer):
        self.model=model
        self.layer=layer
        self.grad=None; self.act=None

        layer.register_forward_hook(lambda m,i,o: setattr(self,"act",o))
        layer.register_backward_hook(lambda m,gi,go: setattr(self,"grad",go[0]))

    def generate(self,img,text_enc,class_idx):
        self.model.zero_grad()
        out=self.model(img,text_enc)
        out[:,class_idx].backward()

        w=torch.mean(self.grad,dim=(2,3),keepdim=True)
        cam=torch.sum(w*self.act,dim=1).squeeze()
        cam=torch.relu(cam)/torch.max(cam)
        return cam.detach().cpu().numpy()

def overlay(img,cam):
    img=img.permute(1,2,0).cpu().numpy()
    img=(img-img.min())/(img.max()-img.min())

    cam=cv2.resize(cam,(img.shape[1],img.shape[0]))
    heat=cv2.applyColorMap(np.uint8(255*cam),cv2.COLORMAP_JET)/255
    out=(heat+img)/np.max(heat+img)

    plt.imshow(out); plt.axis("off"); plt.title("Grad-CAM"); plt.show()