import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils import data_utils


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.data = features
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


class VertexDataset(Dataset):
    """Load one image condition with source polygon vertex counts as labels."""

    def __init__(self, root="data", condition="positive", transform=None):
        super().__init__()

        conditions = ("positive", "negative", "control")
        if condition not in conditions:
            raise ValueError(f"condition must be one of {conditions}")

        root = Path(root)
        image_dir = root / condition
        self.transform = transform

        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")

        with (root / "metadata.json").open(encoding="utf-8") as file:
            metadata = json.load(file)

        if not metadata:
            raise ValueError("Metadata contains no samples")

        self.samples = []
        for filename in sorted(metadata):
            image_path = image_dir / filename
            if not image_path.is_file():
                raise FileNotFoundError(f"Image not found: {image_path}")

            label = int(metadata[filename]["n_vertices"])
            self.samples.append((image_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = np.array(image.convert("L"))

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).unsqueeze(0).float() / 255.0

        return image, label


class BinaryIllusionDataset(Dataset):
    """Load positive images as class 1 and negative images as class 0."""

    def __init__(self, root="data", transform=None):
        super().__init__()
        root = Path(root)
        self.transform = transform
        self.samples = []
        for condition, label in (("positive", 1), ("negative", 0)):
            for image_path in sorted((root / condition).glob("*.png")):
                self.samples.append((image_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = np.array(image.convert("L"))

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).unsqueeze(0).float() / 255.0

        return image, label


class LocalIllusionDataset(Dataset):
    """Load saved control/positive/negative triplets and inducer counts."""

    def __init__(self, root="data", transform=None):
        super().__init__()
        self.root = Path(root)
        self.transform = transform
        with (self.root / "metadata.json").open(encoding="utf-8") as file:
            self.metadata = json.load(file)
        self.filenames = sorted(self.metadata)

    def __len__(self):
        return len(self.filenames)

    def _load_image(self, condition, filename):
        with Image.open(self.root / condition / filename) as image:
            return np.array(image.convert("L"), dtype=np.float32) / 255.0

    def __getitem__(self, index):
        filename = self.filenames[index]
        positive = self._load_image("positive", filename)
        negative = self._load_image("negative", filename)
        control = self._load_image("control", filename)
        n_points = int(self.metadata[filename]["n_points"])

        if self.transform is not None:
            control = self.transform(control)
            positive = self.transform(positive)
            negative = self.transform(negative)

        return control, positive, negative, n_points


class IllusionDataset(Dataset):
    """Generate control/positive/negative images and inducer counts."""

    def __init__(
        self,
        rs=(0, 0.4, 0.8, 1),
        n_vs=(3, 4, 5, 6, 7, 8),
        n_ps=(3, 4, 5, 6),
        es=(0.1, 0.5, 1),
        rads=(0.1, 0.2, 0.4),
        output_shape = (1024, 1024),
        polygon_shape = (600, 600),
        basedist=100,
        contour_px=5,
        shape_type='circle',
        seed=0,
        transform=None,
        repeats=10
        ):
        super().__init__()
        self.contour_px = contour_px
        self.shape_type = shape_type
        self.output_shape = output_shape
        self.polygon_shape = polygon_shape
        self.basedist = basedist
        self.seed = seed
        self.transform=transform
        self.repeats=repeats
        dists = []
        for n_points in (n_ps):
            dists.append(int(self.basedist * 3.0)/ n_points)

        self.combinations = []
        for randomness in rs:
            for n_vertices in n_vs:
                for i, n_points in enumerate(n_ps):
                    for edgy in es:
                        for rad in rads:
                            for dist in dists[i:]:
                                self.combinations.append({
                                    'r': randomness,
                                    'n_v': n_vertices,
                                    'n_p': n_points,
                                    'edgy': edgy,
                                    'rad': rad,
                                    'dist': dist
                                })
        
    def __len__(self):
        return len(self.combinations) * self.repeats

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed+idx)
        idx = idx % len(self.combinations)

        combination = self.combinations[idx]
        randomness = combination['r']
        n_vertices = combination['n_v']
        n_points = combination['n_p']
        edgy = combination['edgy']
        rad = combination['rad']
        mindist = combination['dist']

        control_return = None
        attempt = 0
        while control_return is None:
            attempt += 1
            if attempt > 100:
                raise RuntimeError("Failed to load a valid sample after 100 attempts")
            a = data_utils.get_random_points(n=n_vertices, scale=0.8, randomness=randomness, rng=rng)
            x, y, _ = data_utils.get_bezier_curve(a, rad=rad, edgy=edgy)
            x = np.int16(self.polygon_shape[0] * x)
            y = np.int16(self.polygon_shape[1] * y)
            coords = np.stack([x, y], axis=1)
            mask, coords = data_utils.padded_polygon_mask(coords, self.polygon_shape, self.output_shape)
            sampled = data_utils.sample_points(coords, n=n_points, mindist=mindist * 2.5, rng=rng)
            if sampled is None:
                continue
            out = data_utils.draw_shapes(sampled, mindist=mindist, shape=self.output_shape, shape_type=self.shape_type)
            out[mask] = 0 # carve the illusory polygon
            neg_out = data_utils.shuffle_shapes(out, sampled, mindist=mindist,shape=self.output_shape, shape_type=self.shape_type, rng=rng)
            if neg_out is None:
                continue
            ring = mask - data_utils.erode_mask(mask, self.contour_px) # polygon outline
            control_return = out + ring
            pos_return = out
            neg_return = neg_out
            if self.transform is not None:
                control_return = self.transform(control_return.astype(np.float32))
                pos_return = self.transform(pos_return.astype(np.float32))
                neg_return = self.transform(neg_return.astype(np.float32))
        return control_return, pos_return, neg_return, n_points
