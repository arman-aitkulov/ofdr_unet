from unet_functions import *

split = 0.7
path = join('simulated_data', 'train')
filenames = [fl for fl in listdir(path) if isfile(join(path, fl))]
Nt = len(filenames)

x0_train, y0_train, x0_val, y0_val = processFile(join(path,filenames[0]),split)

y0_train = np.unwrap(y0_train)
y0_val = np.unwrap(y0_val)

x_train = x0_train
y_train = y0_train
x_val = x0_val
y_val = y0_val

for ii in range(2,Nt+1):
    x_train_new, y_train_new, x_val_new, y_val_new = processFile(join(path,filenames[ii-1]),split)
    
    y_train_new = np.unwrap(y_train_new)
    y_val_new = np.unwrap(y_val_new)
    
    x_train = np.concatenate((x_train,x_train_new))
    y_train = np.concatenate((y_train,y_train_new))
    x_val = np.concatenate((x_val,x_val_new))
    y_val = np.concatenate((y_val,y_val_new))
    
del x0_train, y0_train, x0_val, y0_val, x_train_new, y_train_new, x_val_new, y_val_new

x_train, y_train = shuffle(x_train, y_train, random_state=0)

# normalization to [0, 1] (same ranges used by the test code)
x_max = 20
x_min = -20
y_max = np.pi
y_min = - np.pi
x_train = (x_train - x_min)/(x_max - x_min)
y_train = (y_train - y_min)/(y_max - y_min)
x_val = (x_val - x_min)/(x_max - x_min)
y_val = (y_val - y_min)/(y_max - y_min)

X_train = torch.tensor(x_train)
Y_train = torch.tensor(y_train)
dataset = TensorDataset(X_train,Y_train)
data_loader = DataLoader(dataset, batch_size=1, drop_last=False)

X_val = torch.tensor(x_val)
Y_val = torch.tensor(y_val)
val_set = TensorDataset(X_val,Y_val)
val_loader = DataLoader(val_set, batch_size=1, drop_last=False)

model = network_Regression()
criterion= nn.MSELoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)

num_epochs = 100
tloss_list=[]
vloss_list=[]
loss_train_pe =[] # loss per epoch
loss_val_pe = []
for epoch in range(num_epochs):
    running_train_loss = 0
    running_val_loss = 0
    for batch_idx, (data, target) in enumerate(data_loader):
        data, target = Variable(data), Variable(target)
        model.train()
        optimizer.zero_grad()
        output = model(data.float())
        loss = criterion(output, target.float())
        loss.backward()
        optimizer.step()
        if epoch >2:
            if batch_idx % 200 == 0:
                tloss_list.append(loss.data.item())
        if batch_idx % 400 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
            epoch, batch_idx * len(data), len(data_loader.dataset),
            100. * batch_idx / len(data_loader), loss.data.item()))
        running_train_loss += loss.data.item()
    loss_train_pe.append(running_train_loss/len(data_loader))
    # validation part:
    for val_idx, (val_data, val_target) in enumerate(val_loader):
        val_data, val_target = Variable(val_data), Variable(val_target)
        model.eval()
        val_output = model(val_data.float())
        vloss = criterion(val_output, val_target.float())
        if epoch >2:
            if val_idx % 200 == 0:
                vloss_list.append(vloss.data.item())
        if val_idx % 400 == 0:
            print('Validation Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
            epoch, val_idx * len(val_data), len(val_loader.dataset),
            100. * val_idx / len(val_loader), vloss.data.item()))   
        running_val_loss += vloss.data.item()
    loss_val_pe.append(running_val_loss/len(val_loader))

plt.figure()
plt.plot(loss_train_pe)
plt.plot(loss_val_pe)
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.savefig(join('models', 'loss.png'))

# saving the trained model
pickle.dump(model, open(join('models', 'model_trained.sav'), 'wb'))