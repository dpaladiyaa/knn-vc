import torchaudio
import torch
knn_vc = torch.hub.load('bshall/knn-vc', 'knn_vc', prematched=True, trust_repo=True, pretrained=True)

import torchaudio

def process_audio(path):
    wav, sr = torchaudio.load(path)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav,sr,16000)
    wav = wav.mean(0, True)
    torchaudio.save(path, wav, 16000)

def voice_conversion(src_path,ref_paths,src_vad_trigger_level,ref_vad_trigger_level,topk):
    [process_audio(path) for path in ref_paths+[src_path]]
    torchaudio.save('output.wav', knn_vc.match(knn_vc.get_features(src_path,vad_trigger_level=src_vad_trigger_level), knn_vc.get_matching_set(ref_paths,vad_trigger_level=ref_vad_trigger_level), topk=topk)[None], 16000)
    return 'output.wav'

def voices2model(ref_paths,ref_vad_trigger_level):
    [process_audio(path) for path in ref_paths]
    torch.save(knn_vc.get_matching_set(ref_paths,vad_trigger_level=ref_vad_trigger_level), 'model.pt')
    return 'model.pt'

def model2voice_conv(src_path,model_path,src_vad_trigger_level,topk):
    process_audio(src_path)
    torch.save('output.wav', knn_vc.match(knn_vc.get_features(src_path,vad_trigger_level=src_vad_trigger_level), torch.load(model_path), topk=topk)[None], 16000)
    return 'output.wav'
