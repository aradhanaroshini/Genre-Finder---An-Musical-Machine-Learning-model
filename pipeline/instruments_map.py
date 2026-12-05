import librosa as lb
import panns_inference
import pathlib
from panns_inference import AudioTagging, SoundEventDetection, labels

def instrument_mapping(other_audio_path=r"/Users/aradhanaroshini/music-decomposer /data/stem/Taylor Swift - Style/other.wav"):
    other_audio_path = pathlib.Path(other_audio_path)
    if not other_audio_path.exists():
        raise FileNotFoundError(f"Not found: {other_audio_path}")
    
    other_audio,_ = lb.core.load(other_audio_path, sr=3200, mono=True)
    other_audio = other_audio[None, :]

    auto_tag = AudioTagging(checkpoint_path=None,device="CPU")
    clipwise_output,embedding = auto_tag.inference(other_audio)

    sed = SoundEventDetection(checkpoint_path=None, device="cpu")
    framewise_output = sed.inference(audio)  # (1, frames, 527)

    return tags, framewise_output[0], embedding[0]

tags, framewise, embedding = instrument_mapping()
for name, p in tags:
    print(f"{name:30s} {p:.3f}")
