import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os

class Linear_QNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x

    def save(self, file_name='model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class QTrainer:
    def __init__(self, model, lr, gamma, use_target=False, detach_bootstrap=False):
        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.use_target = use_target
        self.detach_bootstrap = detach_bootstrap
        if use_target:
            self.target_model = copy.deepcopy(model)
            self.target_model.eval()
            for p in self.target_model.parameters():
                p.requires_grad_(False)
        else:
            self.target_model = None
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def sync_target(self):
        if self.use_target:
            self.target_model.load_state_dict(self.model.state_dict())

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(np.asarray(state), dtype=torch.float)
        next_state = torch.tensor(np.asarray(next_state), dtype=torch.float)
        action = torch.tensor(np.asarray(action), dtype=torch.long)
        reward = torch.tensor(np.asarray(reward), dtype=torch.float)
        # (n, x)

        if len(state.shape) == 1:
            # (1, x)
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )
        done_t = torch.tensor(done, dtype=torch.float)

        # 1: predicted Q values with current state
        pred = self.model(state)

        # 2: bootstrap Q values for next state, batched
        bootstrap_net = self.target_model if self.use_target else self.model
        if self.use_target or self.detach_bootstrap:
            with torch.no_grad():
                q_next = bootstrap_net(next_state).max(dim=1).values
        else:
            q_next = bootstrap_net(next_state).max(dim=1).values

        Q_new = reward + self.gamma * q_next * (1.0 - done_t)

        action_idx = action.argmax(dim=1)
        target = pred.clone()
        target[torch.arange(len(done_t)), action_idx] = Q_new

        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()

        self.optimizer.step()



