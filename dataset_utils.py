import ast
import os
import glob

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import datasets

import librosa
from tqdm import tqdm
import imagebind.data as data


DATA_PATH = {
    'imagenet': 'data/imagenet/',
    'audiocaps': 'data/AudioCaps/',
    'audioset': 'data/AudioCaps/',
}



TEMPLATES = {
    'imagenet': 'A photo of a {}.'
}

AUDIO_MEAN=-4.268
AUDIO_STD=9.138

def get_embeddings(embs_file, labels, device, dataset_flag, model=None, batch_size=250, device_override=False):
    if embs_file is not None and os.path.isfile(embs_file):
        print(f'Reading label embeddings from {embs_file}...')
        return torch.tensor(np.load(embs_file)).to(device)

    print('No label embeddings found. Generating...')
    if dataset_flag in TEMPLATES:
        labs = np.stack([TEMPLATES[dataset_flag].format(labels[i].split(',')[0]) for i in range(len(labels))])
    else:
        labs = labels

    use_cuda = (not device_override) and str(device).startswith('cuda') and torch.cuda.is_available()
    run_batch_size = min(batch_size, 64) if use_cuda else batch_size

    def _has_native_bf16() -> bool:
        try:
            dev_idx = torch.device(device).index
            if dev_idx is None:
                dev_idx = torch.cuda.current_device()
            if torch.cuda.get_device_capability(dev_idx)[0] < 8:
                return False
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            return True

    def _encode_all(run_on_cuda: bool):
        embs_list = []
        if run_on_cuda:
            model.to(device)
            amp_dtype = torch.bfloat16 if _has_native_bf16() else torch.float16
        else:
            model.cpu()
            amp_dtype = torch.float32
        for i in tqdm(range(int(np.ceil(len(labs) / run_batch_size)))):
            batch = labs[i * run_batch_size:(i + 1) * run_batch_size]
            with torch.inference_mode(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=run_on_cuda):
                out = model.forward(batch, 'text', normalize=False)
            embs_list.append(out.detach().float().cpu())
        return embs_list

    try:
        embs = _encode_all(use_cuda)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print('CUDA OOM while encoding label embeddings; falling back to CPU...')
        embs = _encode_all(False)

    if not device_override:
        model.to(device)

    all_embs = torch.cat(embs, dim=0)
    if embs_file is not None:
        print(f'Writing label embeddings to {embs_file}...')
        print()
        folder_path = os.path.dirname(embs_file)
        if folder_path:
            os.makedirs(folder_path, exist_ok=True)
        np.save(embs_file, all_embs.numpy())
    return all_embs.to(device)


class WrappedImageNetDataset(Dataset):
    def __init__(
        self, dataset, labels, model,
        mapping=None, device='cpu', seed=0,
        embs_input=None, embedding_batch_size=250,
        embedding_override=False
    ):
        self.dataset = dataset
        self.seed = seed
        self.model = model
        np.random.seed(seed=self.seed)
        self.mapping = mapping if mapping is not None else np.random.permutation(len(dataset))
        self.device = device
        self.embs_file = embs_input
        self.label_texts = labels
        if self.embs_file is not None:
            self.labels = get_embeddings(self.embs_file, self.label_texts, self.device, 'imagenet',
                                         self.model, embedding_batch_size, embedding_override)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y_orig_id = self.dataset[idx]
        gt, y_id = self.dataset[self.mapping[idx]]
        if self.embs_file is not None:
            y = self.labels[y_id].to(self.device)
            return torch.squeeze(x), torch.squeeze(y), torch.squeeze(gt), y_id, y_orig_id
        return torch.squeeze(x), torch.squeeze(gt), y_id, y_orig_id


class WrappedAudioCapsDataset(Dataset):
    def __init__(
        self, dataset, model,
        mapping=None, device='cpu', seed=0,
        embs_input=None, embedding_batch_size=250,
        embedding_override=False,
        audio_repr='kaldi_128',
    ):
        self.dataset = dataset
        self.seed = seed
        self.model = model
        self.audio_repr = audio_repr
        np.random.seed(seed=self.seed)
        self.mapping = mapping if mapping is not None else np.random.permutation(len(dataset))
        self.device = device
        self.embs_file = embs_input
        if hasattr(dataset, 'get_all_labels'):
            self.label_texts = list(dict.fromkeys(dataset.get_all_labels()))
        else:
            self.label_texts = list(dict.fromkeys([y for _, y in dataset]))
        if self.embs_file is not None:
            self.labels = get_embeddings(self.embs_file, self.label_texts, self.device, 'AudioCaps',
                                         self.model, embedding_batch_size, embedding_override)
        self.lab_to_id = {l: i for i, l in enumerate(self.label_texts)}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y_orig = self.dataset[idx]
        gt, y_str = self.dataset[self.mapping[idx]]
        y_orig_id, y_str_id = self.lab_to_id[y_orig], self.lab_to_id[y_str]
        if self.model.flag == 'imagebind' and self.audio_repr == 'kaldi_128':
            # Audio should be [clips, 1, mel_bins, time_steps] for ImageBind
            # load_and_transform_audio_data returns [1, clips, 1, mel_bins, time_steps]
            # We need to remove batch dim but keep clips as separate dimension
            x = torch.squeeze(x, dim=0)  # Remove batch dim -> [clips, 1, mel_bins, time_steps]
            gt = torch.squeeze(gt, dim=0)  # Remove batch dim -> [clips, 1, mel_bins, time_steps]
            # Add batch dim for consistency -> [1, clips, 1, mel_bins, time_steps]
            x = x.unsqueeze(0)
            gt = gt.unsqueeze(0)
            x = (0.0001 * torch.randn_like(x)) + x.detach()
        elif self.audio_repr != 'waveform_16k':
            x = (0.0001 * torch.randn_like(x)) + x.detach()
        if self.embs_file is not None:
            y = self.labels[y_str_id].to(self.device)
            if self.audio_repr == 'waveform_16k':
                return x, torch.squeeze(y), gt, y_str_id, y_orig_id
            return torch.squeeze(x), torch.squeeze(y), gt, y_str_id, y_orig_id
        return x, gt, y_str_id, y_orig_id


class AudioDataset(Dataset):
    def __init__(
        self, audio_dir, split_file, extension='wav', device='cpu',
        model_flag='imagebind', audio_repr='kaldi_128',
        sample_rate=16000, audio_duration_s=10.0,
    ):
        self.audio_files = sorted(glob.glob(f'{audio_dir}*.{extension}'))
        self.split = pd.read_csv(split_file, index_col='youtube_id')[['caption']]
        self.device = device
        self.model_flag = model_flag
        self.audio_repr = audio_repr
        self.sample_rate = int(sample_rate)
        self.target_samples = int(round(sample_rate * audio_duration_s))
        assert len(self.audio_files) > 0

    def __len__(self):
        return len(self.audio_files)

    def get_all_labels(self):
        """Return caption strings in dataset order without decoding audio files."""
        return [self.split.loc[self.get_id(path)].iloc[-1].item() for path in self.audio_files]

    def _load_fixed_waveform_16k(self, path):
        wav, _ = librosa.load(path, sr=self.sample_rate, mono=True, dtype=np.float32)
        if len(wav) < self.target_samples:
            wav = np.pad(wav, (0, self.target_samples - len(wav)), mode='constant')
        elif len(wav) > self.target_samples:
            wav = wav[:self.target_samples]
        return torch.from_numpy(wav).to(self.device)

    def __getitem__(self, idx):
        path = self.audio_files[idx]
        if self.audio_repr == 'waveform_16k':
            X = self._load_fixed_waveform_16k(path)
        elif self.model_flag == 'imagebind':
            X = data.load_and_transform_audio_data([path], self.device)
        elif self.model_flag == 'audioclip':
            X = librosa.load(path, sr=44100, dtype=np.float32)[0]
            X = torch.tensor(X).to(self.device)
        else:
            raise NotImplementedError(f'Unsupported audio model_flag={self.model_flag}')
        y = self.split.loc[self.get_id(path)].iloc[-1].item()
        return X, y

    def get_id(self, path):
        return path.split('/')[-1].split('.')[0]


def imagenet_loader(path, model, device='cpu'):
    if model.flag == 'imagebind' or model.flag == 'audioclip':
        return data.load_and_transform_vision_data([path], device)
    elif model.flag == 'openclip':
        image_outputs = []
        with open(path, 'rb') as fopen:
            image = Image.open(fopen).convert('RGB')

        image = model.preprocess(image).to(device)
        image_outputs.append(image)
        return torch.stack(image_outputs, dim=0)
    else:
        raise NotImplementedError()


def load_label_texts(dataset_flag='imagenet'):
    """Load label texts for the given dataset without instantiating a model or decoding media."""
    if dataset_flag == 'imagenet':
        with open(DATA_PATH[dataset_flag] + 'imagenet1000_clsidx_to_labels.txt') as f:
            return ast.literal_eval(f.read().replace('\n', ''))
    elif dataset_flag in ('audiocaps', 'audioset'):
        split_name = 'retrieval_test.csv' if dataset_flag == 'audiocaps' else 'classification_test.csv'
        audio_dir = DATA_PATH[dataset_flag] + 'raw/'
        split_file = DATA_PATH[dataset_flag] + f'splits/{split_name}'
        split = pd.read_csv(split_file, index_col='youtube_id')[['caption']]
        audio_files = sorted(glob.glob(f'{audio_dir}*.wav'))
        if audio_files:
            labels = [
                split.loc[os.path.splitext(os.path.basename(path))[0]].iloc[-1].item()
                for path in audio_files
            ]
        else:
            labels = split['caption'].tolist()
        return list(dict.fromkeys(labels))
    else:
        raise NotImplementedError(f'Unsupported dataset_flag={dataset_flag}')


def _remap_imagenet_wnid_targets(imagenet, root):
    """Ensure ImageNet/ImageFolder targets use canonical 0..999 WNID indices even if <1000 folders exist."""
    wnids = getattr(imagenet, 'wnids', None) or getattr(imagenet, 'classes', [])
    if len(wnids) == 1000 and all(isinstance(w, str) and w.startswith('n') for w in wnids):
        return imagenet

    meta_candidates = [os.path.join(root, 'meta.bin'), os.path.join(root, 'val', 'meta.bin')]
    meta_path = next((p for p in meta_candidates if os.path.isfile(p)), None)
    if meta_path is None:
        raise RuntimeError(
            f"Found {len(wnids)} ImageNet class folders (expected 1000) and no meta.bin in {root}. "
            "Place ImageNet's meta.bin in data/imagenet/ or upload all 1000 synset folders so labels are not shifted."
        )

    try:
        wnid_to_classes = torch.load(meta_path, map_location='cpu', weights_only=False)[0]
    except TypeError:
        wnid_to_classes = torch.load(meta_path, map_location='cpu')[0]

    canonical_wnid_to_idx = {wnid: idx for idx, wnid in enumerate(sorted(wnid_to_classes.keys()))}
    idx_to_wnid = {idx: wnid for wnid, idx in (getattr(imagenet, 'wnid_to_idx', None) or imagenet.class_to_idx).items()}
    remap = {old_idx: canonical_wnid_to_idx[wnid] for old_idx, wnid in idx_to_wnid.items() if wnid in canonical_wnid_to_idx}

    if len(remap) != len(idx_to_wnid):
        missing = [w for w in idx_to_wnid.values() if w not in canonical_wnid_to_idx][:5]
        raise RuntimeError(f"Unrecognized ImageNet folder names in {root}: {missing}")

    if any(old_idx != new_idx for old_idx, new_idx in remap.items()):
        print(
            f"Remapping {len(idx_to_wnid)}/1000 ImageNet val folders to canonical 0..999 class IDs using {meta_path}."
        )
        imagenet.samples = [(path, remap[old_idx]) for path, old_idx in imagenet.samples]
        imagenet.imgs = imagenet.samples
        imagenet.targets = [new_idx for _, new_idx in imagenet.samples]
        imagenet.class_to_idx = {wnid: canonical_wnid_to_idx[wnid] for wnid in idx_to_wnid.values()}
        if hasattr(imagenet, 'wnid_to_idx'):
            imagenet.wnid_to_idx = dict(imagenet.class_to_idx)
    return imagenet


def create_dataset(
    dataset_flag, model=None, mapping=None, device='cpu', embs_input=None, seed=0,
    audio_repr='kaldi_128', sample_rate=16000, audio_duration_s=10.0,
):
    assert model is not None
    if dataset_flag == 'imagenet':
        loader = lambda p: imagenet_loader(p, model, device)
        root = DATA_PATH[dataset_flag]
        val_dir = os.path.join(root, 'val')
        has_meta = os.path.isfile(os.path.join(root, 'meta.bin'))
        has_devkit = os.path.isfile(os.path.join(root, 'ILSVRC2012_devkit_t12.tar.gz'))
        if not (has_meta or has_devkit) and os.path.isdir(val_dir):
            imagenet = datasets.ImageFolder(val_dir, loader=loader)
        elif not (has_meta or has_devkit) and glob.glob(os.path.join(root, 'n[0-9]*')):
            imagenet = datasets.ImageFolder(root, loader=loader)
        else:
            imagenet = datasets.ImageNet(root, split='val', loader=loader)
        imagenet = _remap_imagenet_wnid_targets(imagenet, root)
        labels = load_label_texts(dataset_flag)
        return WrappedImageNetDataset(imagenet, labels, model, mapping, device, seed, embs_input)
    elif dataset_flag == 'audiocaps':
        audiocaps = AudioDataset(DATA_PATH[dataset_flag] + 'raw/',
                                 DATA_PATH[dataset_flag] + 'splits/retrieval_test.csv',
                                 'wav',
                                 model_flag=model.flag,
                                 audio_repr=audio_repr,
                                 sample_rate=sample_rate,
                                 audio_duration_s=audio_duration_s)
        return WrappedAudioCapsDataset(audiocaps, model, mapping, device, seed, embs_input,
                                       audio_repr=audio_repr)
    elif dataset_flag == 'audioset':
        audioset = AudioDataset(DATA_PATH[dataset_flag] + 'raw/',
                                DATA_PATH[dataset_flag] + 'splits/classification_test.csv',
                                'wav',
                                model_flag=model.flag,
                                audio_repr=audio_repr,
                                sample_rate=sample_rate,
                                audio_duration_s=audio_duration_s)
        return WrappedAudioCapsDataset(audioset, model, mapping, device, seed, embs_input,
                                       audio_repr=audio_repr)
    else:
        raise NotImplementedError
