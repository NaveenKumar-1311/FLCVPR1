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
from torchvision import models


import ot
import ot.plot

torch.manual_seed(42)
np.random.seed(42)

if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:5') 
else:  
    cuda3 = torch.device('cpu') 


train_path = './Train'
test_csv_file_path = './Test.csv'


# In[5]:


NUM_CLASSES = 10
IMG_SIZE = 224
BATCH_SIZE = 32


# In[6]:


data_transforms = transformations = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


# In[7]:


train_dataset = datasets.ImageFolder(train_path, transform=data_transforms)
num_train = len(train_dataset)
print('number of training samples :', num_train)


# In[8]:


train_sampler, test_sampler = torch.utils.data.random_split(train_dataset, (round(0.8*len(train_dataset)), round(0.2*len(train_dataset))))


# test_dataset = GTSRB(root_dir='.', csv_file=test_csv_file_path, transform= data_transforms)
print('number of training samples :', len(train_sampler))
print('number of testing samples :', len(test_sampler))



def create_clients(data, num_clients, initial, alpha):
    client_names = ['{}_{}'.format(initial, i+1) for i in range(num_clients)]
    training_data_size = len(data)

    # create a dirichlet distribution with concentration parameter alpha
    proportions = np.random.dirichlet(np.ones(num_clients)*alpha)

    # calculate the number of data samples for each client
    shard_sizes = (proportions * training_data_size).astype(int)
   
    shards = []
    start_idx = 0
    # assign data shards to each client
    for i in range(num_clients):
        shard = torch.utils.data.Subset(data, range(start_idx, start_idx + shard_sizes[i]))
        shards.append(shard)
        start_idx += shard_sizes[i]
        
    for i in range(len(shards)):
        print('client {}: data size: {}'.format(client_names[i], len(shards[i])))
        
    return {client_names[i]: shards[i] for i in range(len(client_names))}

clients = create_clients(train_sampler, num_clients=3,initial='clients', alpha=10)
print('Clients created..done')


def batch_data(data_shard, bs=32):
    '''Takes in a clients data shard and create a tf pytorch dataloaderds object off it
    args:
        shard: a data, label constituting a client's data shard
        bs:batch size
    return:
        pytorch dataloader object'''

    
    trainloader = torch.utils.data.DataLoader(data_shard, batch_size=BATCH_SIZE,
                                            shuffle=False, drop_last= True, num_workers=2)
    
    return trainloader


# In[15]:


#process and batch the training data for each client
clients_batched = dict()
for (client_name, data) in clients.items():
    clients_batched[client_name] = batch_data(data)
    
#process and batch the test set  
test_loader = torch.utils.data.DataLoader(test_sampler, batch_size=BATCH_SIZE,
                                            shuffle=False, num_workers=2, drop_last=True)


# class CustomCNN(nn.Module):

#     def __init__(self):
#         super(CustomCNN, self).__init__()
#         self.conv1 = nn.Conv2d(3, 64, 5)
#         self.conv1_bn = nn.BatchNorm2d(64)
#         self.pool = nn.MaxPool2d(2, 2)
#         self.conv2 = nn.Conv2d(64, 128, 3)
#         self.conv2_bn = nn.BatchNorm2d(128)
#         self.conv3 = nn.Conv2d(128, 256, 1)
#         self.conv3_bn = nn.BatchNorm2d(256)
#         self.conv4 = nn.Conv2d(256, 256, 1)
#         self.conv4_bn = nn.BatchNorm2d(256)
#         self.fc1 = nn.Linear(256 * 8 * 8, 512)
#         self.fc1_bn = nn.BatchNorm1d(512)
#         self.fc2 = nn.Linear(512, 43)
#         self.dropout = nn.Dropout(p=0.5)

#     def forward(self, x):
#         x = self.pool(F.relu(self.conv1(x)))
#         x = self.dropout(self.conv1_bn(x))
#         x = self.pool(F.relu(self.conv2(x)))
#         x = self.dropout(self.conv2_bn(x))
#         x = self.pool(F.relu(self.conv3(x)))
#         x = self.conv3_bn(x)
#         x = self.pool(F.relu(self.conv4(x)))
#         x = self.dropout(self.conv4_bn(x))
#         x = x.view(-1, 256 * 8 * 8)
#         x = F.relu(self.fc1(x))
#         x = self.dropout(self.fc1_bn(x))
#         x = F.softmax(self.fc2(x), -1)
#         return x

CustomCNN = models.resnet18()

#print(CustomCNN)

# print(CustomCNN.fc.out_features) # 1000 



# Freeze training for all layers
# for param in CustomCNN.features.parameters():
#     param.require_grad = False

# Newly created modules have require_grad=True by default
num_features = CustomCNN.fc.in_features
#features = list(CustomCNN.fc.children())[:-1] # Remove last layer
#features.extend([nn.Linear(num_features, NUM_CLASSES)]) # Add our layer with 4 outputs
#CustomCNN.fc = nn.Sequential(*features) # Replace the model fc
CustomCNN.fc = nn.Linear(num_features, NUM_CLASSES)

# In[18]:


def scale_model_weights(client_models, weight_multiplier_list):
    '''function for scaling a models weights'''
    client_model = client_models[0].state_dict()
    for i in range(len(client_models)):
      for k in client_model.keys():
        client_models[i].state_dict()[k].float()*weight_multiplier_list[i]

    return client_models


# In[19]:


def server_aggregate(global_model, client_models):
    """
    This function has aggregation method 'mean'
    """
    ### This will take simple mean of the weights of models ###
    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        global_dict[k] = torch.stack([client_models[i].state_dict()[k].float() for i in range(len(client_models))], 0).mean(0)
    global_model.load_state_dict(global_dict)
#     for model in client_models:
#         model.load_state_dict(global_model.state_dict())
    return global_model


def test(global_model, test_loader, k3):
    """This function test the global model on test data and returns test loss and test accuracy """
    global_model.eval()
    loss = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    test_size = len(test_loader.dataset)
    with torch.no_grad():
        for data, target in test_loader:
            for i in range(32):
                temp = data[i][0].transpose(0, 1)
                data[i][0] = temp[k3,:]
                temp = data[i][1].transpose(0, 1)
                data[i][1] = temp[k3,:]
                temp = data[i][2].transpose(0, 1)
                data[i][2] = temp[k3,:]
            data, target = data.to(cuda3), target.to(cuda3)
            output = global_model(data)
            test_loss += loss(output, target) # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            del data
            del target

    test_loss /= test_size
    acc = correct / test_size

    return acc, test_loss
    
#initialize global model
global_model = CustomCNN.to(cuda3)
global_model.train()

learning_rate = 0.01 
global_epochs = 200
local_epochs = 1

optimizer  = torch.optim.SGD(global_model.parameters(), lr=learning_rate, momentum=0.9)
criterion  = nn.CrossEntropyLoss()
k3 = random.sample(range(224), 224) 
# print(k3)
#commence global training loop
GTA =[]
cs = []
for g_epoch in range(global_epochs):
            
    # get the global model's weights - will serve as the initial weights for all local models
    global_weights = global_model.parameters()
    
    #initial list to collect local model weights after scalling
    scaled_local_weight_list = list()

    #randomize client data - using keys
    client_names= list(clients_batched.keys())
    random_clients = random.sample(client_names, k=3)
    # print(random_clients)
    # random.shuffle(client_names)
    
    #ToDO: a random fraction C of clients is selected and put in client_names_sel
    client_names_sel = random_clients
    # print(client_names_sel)
    
    client_models = []
    scaling_factor = []
    clients_data_list = []

    #loop through each client and create new local model
    for client in tqdm(client_names_sel):
        local_model = CustomCNN.to(cuda3)
        local_model.load_state_dict(global_model.state_dict())
        optimizer  = torch.optim.SGD(local_model.parameters(), lr=learning_rate, momentum=0.9)
        loss_func  = nn.CrossEntropyLoss()
        local_model.train()
        for epoch in range(local_epochs):
          client_data_size = 0
          for batch_idx, (data, target) in enumerate(clients_batched[client]):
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
                output = local_model(data)
                loss = criterion(output, target.long())
                loss.backward()
                optimizer.step()
                del loss
                # torch.cuda.empty_cache()
                del output
                # torch.cuda.empty_cache()
                del data
                # torch.cuda.empty_cache()
                del target
                # torch.cuda.empty_cache()
        client_models.append(local_model)
        clients_data_list.append(client_data_size)
        del local_model
        # torch.cuda.empty_cache()
        
        # print('client_data_size ', clients_data_list)

    tot_data = sum(clients_data_list)
    scaling_factor = [client_data / tot_data for client_data in clients_data_list]
    # scaling_factor.append(1.0) 
    #to get the average over all the local model, we simply take the sum of the scaled weights
    client_models = scale_model_weights(client_models, scaling_factor)
    global_model = server_aggregate(global_model,client_models)
    # global_model = otattackfrombeginning(global_model, g_epoch)
    global_acc, global_loss = test(global_model, test_loader, k3)

    
    GTA.append(global_acc)
    print("Global accuracy",g_epoch, global_acc)
    np.save('fcd-noa-gtsrb.npy', GTA)



print('Federated learning process completed...ok')
print('--------------------------------')
