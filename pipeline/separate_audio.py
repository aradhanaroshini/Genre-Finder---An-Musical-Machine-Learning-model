import demucs.api
from audio_input import input_info

def separate():
    audio, sr, out = input_info()
    separator = demucs.api.Separator(model="htdemucs",device="cpu",progress=True)
    #First Initialize the model used for separation here we use "htdemucs"
    origin, separated = separator.separate_tensor(audio)
    #The song taken as input is separated 
    for stem,source in separated.items():
        demucs.api.save_audio(source, str(out/f"{stem}.wav"), samplerate=separator.samplerate)
        print(f"Audio: {stem}.wav  SAVED")

audio_separated=separate()