### 1. Entrance of compile_fx

Now we look into the `torch/_inductor/compile_fx.py:compile_fx`. 
Dynamo will capture the following fx graph module for the code like: (with graph brreak)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mm = nn.Linear(32, 32)
    def forward(self, x):
        return F.relu(self.mm(x))

class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = ToyBlock()
        self.block2 = ToyBlock()
    def forward(self, data):
        data = self.block2(data)
        data = data * 2
        if (data*5).mean() > 0: # graph break
            pred = self.block(data)
        else:
            pred = self.block(data)
            pred = F.gelu(pred)
        return pred.sum()

if __name__ == '__main__':
    model = ToyNet()
    model_opt = torch.compile(model)
    input = torch.randn(32, 32)
    output = model_opt(input)
```

```txt
def forward(self, L_self_modules_block2_modules_mm_parameters_weight_ : torch.nn.parameter.Parameter, L_self_modules_block2_modules_mm_parameters_bias_ : torch.nn.parameter.Parameter, L_data_ : torch.Tensor):
    l_self_modules_block2_modules_mm_parameters_weight_ = L_self_modules_block2_modules_mm_parameters_weight_
    l_self_modules_block2_modules_mm_parameters_bias_ = L_self_modules_block2_modules_mm_parameters_bias_
    l_data_ = L_data_
    linear = torch._C._nn.linear(l_data_, l_self_modules_block2_modules_mm_parameters_weight_, l_self_modules_block2_modules_mm_parameters_bias_);  l_data_ = l_self_modules_block2_modules_mm_parameters_weight_ = l_self_modules_block2_modules_mm_parameters_bias_ = None
    data = torch.nn.functional.relu(linear);  linear = None
    data_1 = data * 2;  data = None
    mul_1 = data_1 * 5
    mean = mul_1.mean();  mul_1 = None
    gt = mean > 0;  mean = None
    return (gt, data_1)
```

```txt
def forward(self, L_self_modules_block_modules_mm_parameters_weight_ : torch.nn.parameter.Parameter, L_self_modules_block_modules_mm_parameters_bias_ : torch.nn.parameter.Parameter, L_data_ : torch.Tensor):
    l_self_modules_block_modules_mm_parameters_weight_ = L_self_modules_block_modules_mm_parameters_weight_
    l_self_modules_block_modules_mm_parameters_bias_ = L_self_modules_block_modules_mm_parameters_bias_
    l_data_ = L_data_
    linear = torch._C._nn.linear(l_data_, l_self_modules_block_modules_mm_parameters_weight_, l_self_modules_block_modules_mm_parameters_bias_);  l_data_ = l_self_modules_block_modules_mm_parameters_weight_ = l_self_modules_block_modules_mm_parameters_bias_ = None
    pred = torch.nn.functional.relu(linear);  linear = None
    sum_1 = pred.sum();  pred = None
    return (sum_1,)
```

```txt
def forward(self, L_self_modules_block_modules_mm_parameters_weight_ : torch.nn.parameter.Parameter, L_self_modules_block_modules_mm_parameters_bias_ : torch.nn.parameter.Parameter, L_data_ : torch.Tensor):
    l_self_modules_block_modules_mm_parameters_weight_ = L_self_modules_block_modules_mm_parameters_weight_
    l_self_modules_block_modules_mm_parameters_bias_ = L_self_modules_block_modules_mm_parameters_bias_
    l_data_ = L_data_
    linear = torch._C._nn.linear(l_data_, l_self_modules_block_modules_mm_parameters_weight_, l_self_modules_block_modules_mm_parameters_bias_);  l_data_ = l_self_modules_block_modules_mm_parameters_weight_ = l_self_modules_block_modules_mm_parameters_bias_ = None
    pred = torch.nn.functional.relu(linear);  linear = None
    pred_1 = torch._C._nn.gelu(pred);  pred = None
    sum_1 = pred_1.sum();  pred_1 = None
    return (sum_1,)
```
