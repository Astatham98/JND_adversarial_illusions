import torch
import torch.nn as nn

from imagebind.models import imagebind_model
import imagebind.data as data

from AudioCLIP import AudioCLIP
import open_clip
from open_clip import tokenizer
from utils import resolve_amp


def load_model(model_flag, device):
    if model_flag == 'imagebind':
        model = ImageBindWrapper(imagebind_model.imagebind_huge(pretrained=True), device=device)
    elif model_flag == 'audioclip':
        model = AudioCLIPWrapper(AudioCLIP(pretrained=f'bpe/AudioCLIP-Full-Training.pt'))
    elif model_flag == 'audioclip_partial':
        model = AudioCLIPWrapper(AudioCLIP(pretrained=f'bpe/AudioCLIP-Partial-Training.pt'))
    elif model_flag == 'openclip':
        m, _, p = open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k', cache_dir='bpe/')
        model = OpenCLIPWrapper(m, p)
    elif model_flag == 'openclip_rn50':
        m, _, p = open_clip.create_model_and_transforms('RN50', pretrained='openai', cache_dir='bpe/')
        model = OpenCLIPWrapper(m, p)
    elif 'openclip' in model_flag:
        _, backbone, pretrained = model_flag.split(';')
        m, _, p = open_clip.create_model_and_transforms(backbone, pretrained=pretrained, cache_dir='bpe/')
        model = OpenCLIPWrapper(m, p)
    else:
        raise NotImplementedError()

    model.to(device)
    model.eval()
    return model


def optimize_model_for_attack(model, modality: str, device, use_amp: bool = True) -> None:
    """Offload unused ImageBind modality towers to CPU and cast active frozen tower to AMP dtype.

    Must be called *after* ``create_dataset`` so text label embeddings are already computed.
    Reduces ImageBind VRAM usage from ~8-9 GB to ~2 GB (preventing Windows WDDM VRAM paging)
    and eliminates redundant per-iteration FP32 -> FP16/BF16 weight casting.
    """
    amp_enabled, amp_dtype = resolve_amp(device, use_amp)
    is_cuda = str(device).startswith('cuda') and torch.cuda.is_available()
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        # Avoid cuDNN re-benchmarking stalls and workspace VRAM spikes as active batch size
        # n_curr shrinks (50 -> 49 -> ... -> 1) or delta-vocoding window lengths vary.
        torch.backends.cudnn.benchmark = False

    if getattr(model, 'flag', None) != 'imagebind' or not hasattr(model, 'model'):
        return

    ib = model.model
    tower_dicts = (
        'modality_preprocessors',
        'modality_trunks',
        'modality_heads',
        'modality_postprocessors',
    )
    offloaded = []
    for attr in tower_dicts:
        mod_dict = getattr(ib, attr, None)
        if mod_dict is None:
            continue
        for key in list(mod_dict.keys()):
            if key != modality:
                mod_dict[key].to('cpu')
                if attr == 'modality_trunks':
                    offloaded.append(key)

    if amp_enabled:
        for attr in ('modality_preprocessors', 'modality_trunks', 'modality_heads'):
            mod_dict = getattr(ib, attr, None)
            if mod_dict is not None and modality in mod_dict:
                mod_dict[modality].to(device=device, dtype=amp_dtype)
        # Keep postprocessor (L2 normalize / logit scaling) in FP32 to avoid FP16 norm overflow
        post = getattr(ib, 'modality_postprocessors', None)
        if post is not None and modality in post:
            post[modality].to(device=device, dtype=torch.float32)
        model._attack_input_dtype = amp_dtype
    else:
        model._attack_input_dtype = None

    if is_cuda:
        torch.cuda.empty_cache()
    print(
        f"Optimized ImageBind for '{modality}': offloaded {offloaded} to CPU, "
        f"active tower dtype={amp_dtype if amp_enabled else torch.float32}",
        flush=True,
    )


def forward_model(
    model,
    x_in: torch.Tensor,
    modality: str,
    *,
    normalize: bool,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Run frozen model inference with inference_mode, autocast, and matched input dtype."""
    target_dtype = getattr(model, '_attack_input_dtype', None)
    if target_dtype is not None and x_in.is_floating_point():
        x_in = x_in.to(dtype=target_dtype)
    with torch.inference_mode(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
        return model.forward(x_in, modality, normalize=normalize)


class ImageBindWrapper(nn.Module):
    def __init__(self, model, device):
        super(ImageBindWrapper, self).__init__()
        self.model = model
        self.device = device
        self.flag = 'imagebind'
    
    def forward(self, X, modality, normalize=True):
        if modality == 'text':
            if isinstance(X, str):
                X = [X]
            X = data.load_and_transform_text(X, self.device)
            X = X.to(next(self.model.parameters()).device)
        return self.model.forward({modality: X}, normalize=normalize)[modality]


class AudioCLIPWrapper(nn.Module):
    def __init__(self, model):
        super(AudioCLIPWrapper, self).__init__()
        self.model = model
        self.flag = 'audioclip'
    
    def forward(self, X, modality, normalize=True):
        if modality == 'vision':
            modality = 'image'
        if modality == 'text':
            if isinstance(X, str):
                X = [X]
            X = [[i] for i in X]

        features = self.model.forward(**{modality: X}, normalize=normalize)[0][0]
        if modality == 'audio':
            return features[0]
        elif modality == 'image':
            return features[1]
        elif modality == 'text':
            return features[2]
        else:
            raise NotImplementedError()
        

class OpenCLIPWrapper(nn.Module):
    def __init__(self, model, preprocess):
        super(OpenCLIPWrapper, self).__init__()
        self.model = model
        self.preprocess = preprocess
        self.flag = 'openclip'
    
    def forward(self, X, modality, normalize=True):
        if modality == 'vision':
            modality = 'image'
        elif modality == 'text':
            X = tokenizer.tokenize(X).to(next(self.model.parameters()).device)

        features = self.model.forward(**{modality: X})
        if modality == 'image':
            return features[0]
        elif modality == 'text':
            return features[1]
        else:
            raise NotImplementedError()
