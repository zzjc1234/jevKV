"""InternVL embeddings shared by decision training and the HiMe adapter."""

from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def encode_text(model, tokenizer, value: str, *, device):
    ids = tokenizer(value, add_special_tokens=False, return_tensors="pt").input_ids[0].to(device)
    return model.model.language_model.get_input_embeddings()(ids)


def encode_plan(model, tokenizer, plan: str, *, device):
    return encode_text(
        model,
        tokenizer,
        "<|im_start|>user\nDetermine if the current subtask is complete.\n"
        f"Subtask: {plan}\nRecent frames in chronological order:\n",
        device=device,
    )


def encode_suffix(model, tokenizer, *, device):
    return encode_text(model, tokenizer, "\n<|im_end|>\n<|im_start|>assistant\n", device=device)


def _vision_dimensions(size):
    if isinstance(size, int):
        size = (size, size)
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in size)
    ):
        raise ValueError("vision image_size must contain positive height and width")
    return tuple(size)


def vision_size(model):
    """Return the configured vision height and width without assuming a fixed resolution."""
    return _vision_dimensions(model.config.vision_config.image_size)


def preprocess_frames(frames: list[bytes], size, *, device, dtype):
    """Resize and normalize RGB frames using InternVL's configured input dimensions."""
    if not frames:
        raise ValueError("at least one frame is required")
    height, width = _vision_dimensions(size)
    pixels = []
    for image_bytes in frames:
        with Image.open(BytesIO(image_bytes)) as image:
            rgb = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1)
            pixels.append(
                resize(
                    rgb, [height, width], interpolation=InterpolationMode.BICUBIC, antialias=True
                )
            )
    pixel_values = torch.stack(pixels).float().div_(255)
    return ((pixel_values - MEAN) / STD).to(device=device, dtype=dtype)


def encode_frames(model, tokenizer, frames: list[bytes], *, device):
    """Project RGB image bytes to image-marker-wrapped language embeddings."""
    pixel_values = preprocess_frames(frames, vision_size(model), device=device, dtype=model.dtype)

    visual = model.model.get_image_features(
        pixel_values, vision_feature_layer=-1, vision_feature_select_strategy="default"
    )
    opening = encode_text(model, tokenizer, "<img>", device=device)
    closing = encode_text(model, tokenizer, "</img>\n", device=device)
    return [torch.cat((opening, frame, closing)) for frame in visual]


def read_frame(root: Path, source: str | list[str]) -> bytes:
    """Read one frame or combine simultaneous camera views horizontally."""
    if isinstance(source, str):
        return (root / source).read_bytes()
    if not source or not all(isinstance(path, str) for path in source):
        raise ValueError("frame must be a path or a nonempty list of camera paths")
    images = []
    for path in source:
        with Image.open(root / path) as image:
            images.append(image.convert("RGB"))
    height = max(image.height for image in images)
    resized = [
        image.resize((round(image.width * height / image.height), height), Image.Resampling.BICUBIC)
        for image in images
    ]
    combined = Image.new("RGB", (sum(image.width for image in resized), height))
    offset = 0
    for image in resized:
        combined.paste(image, (offset, 0))
        offset += image.width
    output = BytesIO()
    combined.save(output, format="PNG")
    return output.getvalue()


def encode_bytes_example(model, tokenizer, plan: str, frames: list[bytes], *, device):
    """Encode a plan and already-read chronological frame bytes."""
    if not frames:
        raise ValueError("at least one frame is required")
    with torch.no_grad():
        image_blocks = encode_frames(model, tokenizer, frames, device=device)
        prefix = encode_plan(model, tokenizer, plan, device=device)
        suffix = encode_suffix(model, tokenizer, device=device)
        live = torch.cat((image_blocks[-1], suffix))
    return prefix.detach(), [x.detach() for x in image_blocks[:-1]], live.detach()


def encode_example(model, tokenizer, row: dict, root: Path, *, device, max_frames: int):
    """Encode a plan and chronological frame paths as prefix, blocks and live suffix."""
    frames = row["frames"][-max_frames:]
    if not frames or max_frames < 1:
        raise ValueError("at least one frame and a positive max_frames are required")
    return encode_bytes_example(
        model, tokenizer, row["plan"], [read_frame(root, frame) for frame in frames], device=device
    )


def split_plan_block(prefix, blocks, prefix_tokens: int):
    """Move the tail of the encoded prompt into a separate cache block without retokenizing."""
    if prefix_tokens == 0:
        return prefix, blocks
    if prefix_tokens < 0 or prefix_tokens >= len(prefix):
        raise ValueError("prefix_tokens must leave a nonempty plan block")
    return prefix[:prefix_tokens], [prefix[prefix_tokens:], *blocks]
