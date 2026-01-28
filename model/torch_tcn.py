import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
import torch.optim as optim
from tqdm import tqdm

class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Creates a temporal block.
    Args:
        n_inputs (int): number of inputs.
        n_outputs (int): size of fully connected layers.
        kernel_size (int): kernel size along temporal axis of convolution layers within the temporal block.
        dilation (int): dilation of convolution layers along temporal axis within the temporal block.
        padding (int): padding
        dropout (float): dropout rate
    Returns:
        tuple of output layers
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding): #, dropout=0.2
        super(TemporalBlock, self).__init__()
        self.conv1 = spectral_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.PReLU()
        #self.dropout1 = nn.Dropout(dropout)

        self.conv2 = spectral_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.PReLU()
        #self.dropout2 = nn.Dropout(dropout)
        if padding == 0:
            self.net = nn.Sequential(self.conv1, self.relu1, self.conv2, self.relu2)
        else:
            self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.conv2, self.chomp2, self.relu2)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.PReLU()
        self.init_weights()


    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.5)
        self.conv2.weight.data.normal_(0, 0.5)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.5)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return out,  self.relu(out + res)
    

class Generator(nn.Module):
    """Generator: nz to 1 Causal temporal convolutional network with skip connections.
       This network uses 1D convolutions in order to model multiple timeseries co-dependency.
       
    Args:
        nz (int): Number of input noise channels. Default: 3
        hidden_channels (int): Number of hidden channels in TCN blocks. Default: 80
        dilations (list): List of dilation factors for temporal blocks. Default: [1, 2, 4, 8, 16, 32]
                         Receptive field = 1 + 2 * sum(dilations)
    """ 
    def __init__(self, nz=3, hidden_channels=80, dilations=None):
        super(Generator, self).__init__()
        if dilations is None:
            dilations = [1, 2, 4, 8, 16, 32]  # Default: receptive field = 127
        self.nz = nz
        self.hidden_channels = hidden_channels
        self.dilations = dilations
        self.receptive_field = 1 + 2 * sum(dilations)
        
        self.tcn = nn.ModuleList([TemporalBlock(nz, hidden_channels, kernel_size=1, stride=1, dilation=1, padding=0),
                                 *[TemporalBlock(hidden_channels, hidden_channels, kernel_size=2, stride=1, dilation=i, padding=i) for i in dilations]])
        self.last = nn.Conv1d(hidden_channels, 1, kernel_size=1, stride=1, dilation=1)

    def forward(self, x):
        skip_layers = []
        for layer in self.tcn:
            skip, x = layer(x)
            skip_layers.append(skip)
        x = self.last(x + sum(skip_layers))
        return x


class Discriminator(nn.Module):
    """Discriminator: 1 to 1 Causal temporal convolutional network with skip connections.
       This network uses 1D convolutions in order to model multiple timeseries co-dependency.
       
    Args:
        seq_len (int): Sequence length of input time series
        hidden_channels (int): Number of hidden channels in TCN blocks. Default: 80
        dilations (list): List of dilation factors for temporal blocks. Default: [1, 2, 4, 8, 16, 32]
    """ 
    def __init__(self, seq_len, hidden_channels=80, dilations=None):
        super(Discriminator, self).__init__()
        if dilations is None:
            dilations = [1, 2, 4, 8, 16, 32]  # Default: receptive field = 127
        self.seq_len = seq_len
        self.hidden_channels = hidden_channels
        self.dilations = dilations
        
        self.tcn = nn.ModuleList([TemporalBlock(1, hidden_channels, kernel_size=1, stride=1, dilation=1, padding=0),
                                 *[TemporalBlock(hidden_channels, hidden_channels, kernel_size=2, stride=1, dilation=i, padding=i) for i in dilations]])
        self.last = nn.Conv1d(hidden_channels, 1, kernel_size=1, dilation=1)
        self.to_prob = nn.Sequential(nn.Linear(seq_len, 1), nn.Sigmoid())

    def forward(self, x):
        skip_layers = []
        for layer in self.tcn:
            skip, x = layer(x)
            skip_layers.append(skip)
        x = self.last(x + sum(skip_layers))
        return self.to_prob(x).squeeze()


class GAN:
    def __init__(self, generator, discriminator, lambda_gp=10, n_critic=5) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.lambda_gp = lambda_gp  # Gradient penalty coefficient
        self.n_critic = n_critic    # Train discriminator n times per generator update
        
        # Use different betas for WGAN-GP (paper recommends betas=(0.0, 0.9))
        self.disc_optimizer = optim.Adam(self.discriminator.parameters(), lr=1e-4, betas=(0.0, 0.9), eps=1e-08)
        self.gen_optimizer = optim.Adam(self.generator.parameters(), lr=1e-4, betas=(0.0, 0.9), eps=1e-08)
        
        # Loss history for tracking training progress
        self.disc_losses = []
        self.gen_losses = []
        self.epoch_disc_losses = []
        self.epoch_gen_losses = []

    def gradient_penalty(self, real, fake, device):
        """Compute gradient penalty for WGAN-GP"""
        batch_size = real.size(0)
        epsilon = torch.rand(batch_size, 1, 1, device=device)
        epsilon = epsilon.expand_as(real)
        
        interpolated = epsilon * real + (1 - epsilon) * fake
        interpolated.requires_grad_(True)
        
        prob_interpolated = self.discriminator(interpolated)
        
        gradients = torch.autograd.grad(
            outputs=prob_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(prob_interpolated),
            create_graph=True,
            retain_graph=True
        )[0]
        
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = torch.mean((gradient_norm - 1) ** 2)
        
        return gradient_penalty

    def train(self, dataloader, nz, num_epochs, clip, device, generator_path):
        # Note: 'clip' parameter is ignored when using gradient penalty (WGAN-GP)
        t = tqdm(range(num_epochs))
        
        for epoch in t:
            batch_disc_losses = []
            batch_gen_losses = []
            
            for idx, data in enumerate(dataloader, 0):
                real = data.to(device)
                batch_size = real.size(0)
                
                # ============ Train Discriminator ============
                self.discriminator.zero_grad()
                
                # Generate fake data
                noise = torch.randn(batch_size, nz, real.size(2), device=device)
                fake = self.generator(noise).detach()
                
                # Compute critic scores
                real_validity = self.discriminator(real)
                fake_validity = self.discriminator(fake)
                
                # Compute gradient penalty
                gp = self.gradient_penalty(real, fake, device)
                
                # WGAN-GP loss: maximize E[D(real)] - E[D(fake)] - lambda * GP
                disc_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + self.lambda_gp * gp
                disc_loss.backward()
                self.disc_optimizer.step()
                
                batch_disc_losses.append(disc_loss.item())
                self.disc_losses.append(disc_loss.item())
        
                # ============ Train Generator every n_critic steps ============
                if idx % self.n_critic == 0:
                    self.generator.zero_grad()
                    
                    # Generate new fake samples
                    noise = torch.randn(batch_size, nz, real.size(2), device=device)
                    fake = self.generator(noise)
                    
                    # Generator wants to maximize D(fake) = minimize -D(fake)
                    gen_loss = -torch.mean(self.discriminator(fake))
                    gen_loss.backward()
                    self.gen_optimizer.step()
                    
                    batch_gen_losses.append(gen_loss.item())
                    self.gen_losses.append(gen_loss.item())
            
            # Store epoch-level average losses
            epoch_disc_avg = sum(batch_disc_losses) / len(batch_disc_losses)
            epoch_gen_avg = sum(batch_gen_losses) / len(batch_gen_losses) if batch_gen_losses else 0
            self.epoch_disc_losses.append(epoch_disc_avg)
            self.epoch_gen_losses.append(epoch_gen_avg)
            
            t.set_description(f'Epoch {epoch+1}/{num_epochs} | D: {epoch_disc_avg:.4f} | G: {epoch_gen_avg:.4f}')
            torch.save(self.generator, f'{generator_path}trained_generator_epoch_{epoch}.pth')
        
        print(f'\n{"="*50}')
        print(f'Training Complete!')
        print(f'Final D Loss: {self.epoch_disc_losses[-1]:.6f}')
        print(f'Final G Loss: {self.epoch_gen_losses[-1]:.6f}')
        print(f'{"="*50}')
        
        return self.epoch_disc_losses, self.epoch_gen_losses
