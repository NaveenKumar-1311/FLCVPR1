#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torchvision import utils as vutils, datasets, transforms
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import SubsetRandomSampler
from torch import nn
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
import numpy as np
import pandas as pd
import random
from imutils import paths
from random import randint
import os
from PIL import Image as Image


# In[2]:


torch.manual_seed(42)
np.random.seed(42)

if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:0') 
else:  
    cuda3 = torch.device('cpu') 


# In[3]:


class GTSRB(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):

        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            idx = idx.tolist()
        filename = self.df.iloc[index, 7]
        label = self.df.iloc[index, 6]
        image = Image.open(os.path.join(self.root_dir, filename))
        if self.transform is not None:
            image = self.transform(image)
        return image, label


# In[4]:


dataset_path = '/media/data/naveen/fgcs/New_Arch/archive/'
train_path = dataset_path+'/Train'

NUM_CLASSES = 62
IMG_SIZE = 150
BATCH_SIZE = 64

data_transforms = transformations = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = datasets.ImageFolder(train_path, transform=data_transforms)
num_train = len(train_dataset)
print('Total data :', num_train)

train_sampler, test_dataset = torch.utils.data.random_split(train_dataset, (round(0.8*len(train_dataset)), round(0.2*len(train_dataset))))
print('number of training samples :', len(train_sampler))
print('number of testing samples :', len(test_dataset))


# In[5]:


def randomize_clients_data(train_size, num_clients, minimum_size):
    assert train_size >= num_clients >= 1
    assert minimum_size*num_clients <= train_size

    data_per_client = []
    max = train_size//num_clients
    for idx in range(num_clients-1):
      data_per_client.append(randint(minimum_size,max))
      max = (train_size-sum(data_per_client))//(num_clients-len(data_per_client))
    data_per_client.append(train_size-sum(data_per_client))
    return data_per_client


def create_clients(data,num_clients, initial='clients'):
    ''' return: a dictionary with keys clients' names and value as 
                data shards - tuple of images and label lists.
        args: 
            image_list: a list of numpy arrays of training images
            label_list:a list of binarized labels for each image
            num_client: number of fedrated members (clients)
            initials: the clients'name prefix, e.g, clients_1 
            
    '''
    #create a list of client names
    client_names = ['{}_{}'.format(initial, i+1) for i in range(num_clients)]
    training_data_size = len(data)

    train_idx = list(range(training_data_size))

    size = len(data)//num_clients
    shards = [torch.utils.data.Subset(data,list(range(i, i + size))) for i in range(0, size*num_clients, size)]
    for i in range(len(shards)):
      print('client ' , i , ' : data size: ', len(shards[i]))

    #number of clients must equal number of shards
    assert(len(shards) == len(client_names))

    return {client_names[i] : shards[i] for i in range(len(client_names))} 

clients = create_clients(train_sampler,num_clients=3)
print('Clients created..done')


# In[6]:


def batch_data(data_shard, bs=32):
 
    trainloader = torch.utils.data.DataLoader(data_shard, batch_size=BATCH_SIZE,
                                            shuffle=False, drop_last= True, num_workers=2)
    
    return trainloader

#process and batch the training data for each client
clients_batched = dict()
for (client_name, data) in clients.items():
    clients_batched[client_name] = batch_data(data)
    
#process and batch the test set  
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE,
                                            shuffle=False, num_workers=2, drop_last=True)


# ### Model

# In[7]:


class CustomCNN(nn.Module):

    def __init__(self):
        super(CustomCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, 5)
        self.conv1_bn = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(64, 128, 3)
        self.conv2_bn = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, 1)
        self.conv3_bn = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 256, 1)
        self.conv4_bn = nn.BatchNorm2d(256)
        self.fc1 = nn.Linear(256 * 8 * 8, 512)
        self.fc1_bn = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 62)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.dropout(self.conv1_bn(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout(self.conv2_bn(x))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.conv3_bn(x)
        x = self.pool(F.relu(self.conv4(x)))
        x = self.dropout(self.conv4_bn(x))
        x = x.view(-1, 256 * 8 * 8)
        x = F.relu(self.fc1(x))
        x = self.dropout(self.fc1_bn(x))
        x = F.softmax(self.fc2(x), -1)
        return x


# In[8]:


def scale_model_weights(client_models, weight_multiplier_list):
    client_model = client_models[0].state_dict()
    for i in range(len(client_models)):
      for k in client_model.keys():
        client_models[i].state_dict()[k].float()*weight_multiplier_list[i]

    return client_models

def server_aggregate(global_model, client_models):
    
    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        global_dict[k] = torch.stack([client_models[i].state_dict()[k].float() for i in range(len(client_models))], 0).mean(0)
    global_model.load_state_dict(global_dict)

    return global_model

def testdef(global_model, test_loader, k3):
    global_model.eval()
    loss = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    test_size = len(test_loader.dataset)
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(cuda3), target.to(cuda3)
            for i in range(64):
                temp = data[i][0].transpose(0, 1)
                data[i][0] = temp[k3,:]
                temp = data[i][1].transpose(0, 1)
                data[i][1] = temp[k3,:]
                temp = data[i][2].transpose(0, 1)
                data[i][2] = temp[k3,:]
            output = global_model(data)
            test_loss += loss(output, target) # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            del data
            del target

    print(correct, test_size)
    test_loss /= test_size
    acc = correct / test_size

    return acc, test_loss


# ## Training FL on normal data

# In[ ]:


#initialize global model
global_model = CustomCNN().to(cuda3)

best_model = CustomCNN.to(cuda3)
best_model.load_state_dict(torch.load('./goodteachermodel.pt'))
best_model.eval()

learning_rate = 0.01 
global_epochs = 500
local_epochs = 1

optimizer  = torch.optim.SGD(global_model.parameters(), lr=learning_rate, momentum=0.9)
criterion  = nn.CrossEntropyLoss()
k3 = random.sample(range(150), 150) 
GTAN = []
for g_epoch in range(global_epochs):
            
    global_weights = global_model.parameters()
    
    scaled_local_weight_list = list()

    client_names= list(clients_batched.keys())
    random.shuffle(client_names)
    
    client_names_sel = client_names
    print(client_names_sel)
    
    client_models = []
    scaling_factor = []
    clients_data_list = []
    
    for client in tqdm(client_names_sel):
        local_model = CustomCNN().to(cuda3)
        local_model.load_state_dict(global_model.state_dict())
        optimizer  = torch.optim.SGD(local_model.parameters(), lr=learning_rate, momentum=0.9)
        loss_func  = nn.CrossEntropyLoss()
        local_model.train()

        for epoch in range(local_epochs):
            client_data_size = 0
            for batch_idx, (data, target) in enumerate(clients_batched[client]):
                    # print("I am here", batch_idx)
                    #KL divergence
                    data, target = data.to(cuda3), target.to(cuda3)
                    output1 = best_model(data)
                    for img in data:
                        temp = img[0].transpose(0, 1)
                        img[0] = temp[k3,:]
                        temp = img[1].transpose(0, 1)
                        img[1] = temp[k3,:]
                        temp = img[2].transpose(0, 1)
                        img[2] = temp[k3,:]  
                    client_data_size += len(target)
                    # print('client_data_size ', client_data_size)
                    data, target = data.to(cuda3), target.to(cuda3)
                    optimizer.zero_grad()
                    output2 = local_model(data)
                    # if epoch == 0:
                    #     print(torch.argmax(F.softmax(output1[0])),torch.argmax(F.softmax(output2[0])), target[0])
                    loss1 = criterion(output2, target.long())
                    # print("Loss1", loss1)
                    output1 = output1.cpu()
                    output2 = output2.cpu()

                    # Convert the tensors to NumPy arrays
                    # output1 = output1.detach().numpy()
                    # output2 = output2.detach().numpy()
                    # print(output1.shape, output2.shape)

                    loss2 = []
                    for l in range(output1.shape[0]):
                        # print(output1[l])
                        # print(output2[l])
                        loss2.append(sum(F.softmax(output2[l]) * torch.log(F.softmax(output2[l])/ F.softmax(output1[l]))))
                        # break
                    # loss2 = torch.mean(output1 * torch.log(output1/ output2))
                    # loss2 = F.kl_div(rel_entr(output1,output2))
                    loss2 = sum(loss2)
                    # print("Loss2", loss2)
                    # print("loss1:", loss1.item())
                    # print("loss2:", loss2.item())

                    # Detach loss2 and move it to the CPU
                    # loss2 = loss2.cpu()
                    # temp = loss1.item() + loss2.item()
                    loss1 = loss1 + 0.5 * loss2.item()
                    # print("loss1:", epoch, loss1)

                    # pksb

                    loss1.backward()
                    optimizer.step()
                    # del loss1
                    # torch.cuda.empty_cache()
                    del output1
                    del output2
                    # torch.cuda.empty_cache()
                    del data
                    # torch.cuda.empty_cache()
                    del target

        client_models.append(local_model)
        clients_data_list.append(client_data_size)
        del local_model
    

    tot_data = sum(clients_data_list)
    scaling_factor = [client_data / tot_data for client_data in clients_data_list]
    client_models = scale_model_weights(client_models, scaling_factor)
    global_model = server_aggregate(global_model,client_models)
    
    global_acc, global_loss = testdef(global_model, test_loader, k3)
    print('global_epochs: {} | global_loss: {} | global_accuracy: {}'.format(g_epoch+1, global_loss, global_acc))
    GTAN.append(global_acc)
    np.save('FCD3C_kbts.npy',GTAN)
    
print('Federated learning process completed...ok')
print('--------------------------------')

global_acc, global_loss = testdef(global_model, test_loader, k3)
print('global_epochs: {} | global_accuracy: {}'.format(g_epoch+1, global_acc))

