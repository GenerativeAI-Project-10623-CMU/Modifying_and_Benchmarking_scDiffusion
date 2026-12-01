
import torch

RANK = 16
ALPHA = 16

class LoRALinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int, *, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__(in_features, out_features, device=device, dtype=dtype)

        self.weight.requires_grad = False
        self.bias.requires_grad = False

        self.scaling = ALPHA/RANK
        self.A = torch.nn.Parameter(torch.zeros((RANK, in_features), device=device, dtype = dtype))
        self.B = torch.nn.Parameter(torch.zeros((out_features, RANK), device=device, dtype = dtype))

        torch.nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
    
    @classmethod
    def from_linear(cls, linear: torch.nn.Linear):

        lora = cls(linear.in_features, linear.out_features, device=linear.weight.device, dtype=linear.weight.dtype)
        
        lora.weight = torch.nn.Parameter(linear.weight.data, requires_grad=False)
        lora.bias = torch.nn.Parameter(linear.bias.data, requires_grad=False)

        return lora

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = torch.nn.functional.linear(x, self.weight, self.bias)
        update = (x.to(self.weight.dtype) @ self.A.T) @ self.B.T

        return base + (self.scaling * update).to(base.dtype)
    
    def to_linear(self, requires_grad: bool = False) -> torch.nn.Linear:
        linear = torch.nn.Linear(self.in_features, self.out_features, device=self.weight.device, dtype=self.weight.dtype)
        update = self.weight + self.scaling * (self.B @ self.A)

        linear.weight = torch.nn.Parameter(update, requires_grad=requires_grad)
        linear.bias = torch.nn.Parameter(self.bias.data, requires_grad=requires_grad)

        return linear
    
def apply_lora(model):
    for p in model.parameters():
        p.requires_grad = False

    for net in (model.encoder, model.decoder):
        targets = [
            name for name, m in net.named_modules()
            if isinstance(m, torch.nn.Linear) and not isinstance(m, LoRALinear)
        ]
        for name in targets:
            parent_name, _, child_name = name.rpartition(".")
            parent = net.get_submodule(parent_name) if parent_name else net
            setattr(parent, child_name, LoRALinear.from_linear(net.get_submodule(name)))

    return model

@torch.no_grad()
def merged_state_dict(model):
    sd = dict(model.state_dict())
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            lin = m.to_linear()
            sd[f"{name}.weight"] = lin.weight
            sd[f"{name}.bias"] = lin.bias
            del sd[f"{name}.A"], sd[f"{name}.B"]
    return sd