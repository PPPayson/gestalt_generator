import torch
from timm.data.transforms import str_to_interp_mode
from torchvision import transforms

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
        
def binary_accuracy(output, target):
    with torch.no_grad():
        output = output > 0
        return torch.sum(output==target).item()/len(target)*100

def get_basic_transform(data_config):
    input_size = data_config['input_size']
    if isinstance(input_size, (tuple, list)):
        input_size = input_size[-2:]
    else:
        input_size = (input_size, input_size)

    mean = (data_config['mean'][0],)
    std = (data_config['std'][0],)
    interpolation = data_config['interpolation']

    tf = [
        transforms.ToTensor(),
        transforms.Resize(
            input_size,
            interpolation=str_to_interp_mode(interpolation),
        ),
        transforms.Normalize(mean=mean, std=std),
    ]

    return transforms.Compose(tf)