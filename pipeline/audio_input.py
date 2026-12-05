import numpy as np
import pandas as pd
import torch
import librosa as lb
import soundfile as sf
import pathlib

def input_info(path_audio = r"/Users/aradhanaroshini/music-decomposer /data/Taylor Swift - Style.mp3"
):
    path_audio = pathlib.Path(path_audio)
    if not path_audio.exists():
        raise FileNotFoundError(f"Not found: {path_audio}")

    out = path_audio.parent / "stem" / path_audio.stem
    out.mkdir(parents=True, exist_ok=True)
    try:
        data, sr = sf.read(path_audio, dtype="float32", always_2d=True)  
        #The output will be in the form of numpy ndarray
        audio = torch.from_numpy(data.T.copy())      
        #This is used for converting the ndarray to a Tensor                    
    except Exception as e:
        print("soundfile failed, falling back to librosa:", e)
        data, sr = lb.load(path_audio, sr=None, mono=False)
        audio = torch.from_numpy(np.atleast_2d(data).astype(np.float32))

    #Understanding the Audio Data Loaded
    shape=audio.shape
    print("The number of samples of the input data is: ", shape)
    print("The Sample Rate is: ",sr)
    print("Duration of the audio is: ",(shape[0]/sr))

    return audio, sr, out


